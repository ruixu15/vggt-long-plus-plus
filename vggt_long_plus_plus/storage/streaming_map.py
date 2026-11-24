"""Revisioned map blocks: immutable local points and transactional corrections."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np


def _archive(**arrays):
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


@dataclass(frozen=True)
class LayerSelection:
    frames: np.ndarray
    offsets: np.ndarray
    labels: np.ndarray

    def coefficients(self, corrections):
        result = np.zeros(len(self.labels))
        for frame, start, end in zip(
            self.frames, self.offsets[:-1], self.offsets[1:], strict=True
        ):
            if int(frame) in corrections:
                result[start:end] = corrections[int(frame)][self.labels[start:end]]
        return result


def pack_geometry(samples, colors):
    """Retain sample identity and raw local geometry across all later revisions."""
    frames = np.array(list(samples), dtype=np.int64)
    offsets = np.r_[0, np.cumsum([len(item.points) for item in samples.values()])]
    point_layers, labels, layer_offsets = [], [], [0]
    for item in samples.values():
        unique, inverse = np.unique(item.layer_ids, return_inverse=True)
        labels.append(unique)
        point_layers.append(inverse + layer_offsets[-1])
        layer_offsets.append(layer_offsets[-1] + len(unique))
    selection = LayerSelection(
        frames, np.asarray(layer_offsets), np.concatenate(labels).astype(np.int32)
    )
    blob = _archive(
        frames=frames,
        offsets=offsets,
        points=np.concatenate([item.points for item in samples.values()]),
        colors=np.concatenate(colors),
        centers=np.stack([item.center for item in samples.values()]),
        point_layers=np.concatenate(point_layers).astype(np.int32),
    )
    return blob, selection


class MapBlockWriter:
    """One writer; WAL readers hold a coherent revision while updates continue."""

    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        with self.connection:
            self.connection.execute(
                "CREATE TABLE geometry (chunk_id INTEGER PRIMARY KEY, data BLOB NOT NULL)"
            )
            self.connection.execute(
                "CREATE TABLE state (chunk_id INTEGER PRIMARY KEY, world BLOB NOT NULL, coefficients BLOB NOT NULL)"
            )
        self.selections = {}
        self.coefficients = {}
        self.world = {}

    def publish(self, new_geometry, corrections, transforms):
        changed = {
            w
            for w, world in transforms.items()
            if w in self.world and not np.array_equal(world, self.world[w])
        }
        new_selections = {}
        # Geometry and all dependent corrections become visible in one commit.
        with self.connection:
            for w, (geometry, selection) in new_geometry:
                self.connection.execute(
                    "INSERT INTO geometry VALUES (?, ?)", (w, geometry)
                )
                new_selections[w] = selection
                changed.add(w)
            coefficients = {}
            for w, correction in corrections.items():
                selection = new_selections.get(w, self.selections.get(w))
                if selection is None:
                    continue
                value = selection.coefficients(correction)
                if w not in self.coefficients or not np.array_equal(
                    value, self.coefficients[w]
                ):
                    coefficients[w] = value
                    changed.add(w)
            for w in changed - coefficients.keys():
                coefficients[w] = (
                    self.coefficients[w]
                    if w in self.coefficients
                    else np.zeros(len(new_selections[w].labels))
                )
            world = {
                w: np.array(
                    transforms[w] if w in transforms else self.world[w],
                    dtype="<f8",
                    copy=True,
                )
                for w in changed
            }
            rows = [
                (
                    w,
                    world[w].tobytes(),
                    np.asarray(coefficients[w], dtype="<f8").tobytes(),
                )
                for w in sorted(changed)
            ]
            self.connection.executemany(
                "INSERT INTO state VALUES (?, ?, ?) "
                "ON CONFLICT(chunk_id) DO UPDATE SET "
                "world=excluded.world, "
                "coefficients=excluded.coefficients",
                rows,
            )
        self.selections.update(new_selections)
        self.coefficients.update(coefficients)
        self.world.update(world)

    def close(self):
        self.connection.close()


class MapSnapshot:
    def __init__(self, connection):
        self.connection = connection

    def chunks(self):
        query = (
            "SELECT g.chunk_id, g.data, s.world, s.coefficients "
            "FROM geometry g JOIN state s USING(chunk_id) ORDER BY g.chunk_id"
        )
        for window, blob, world_blob, coefficient_blob in self.connection.execute(
            query
        ):
            world = np.frombuffer(world_blob, dtype="<f8").reshape(4, 4)
            coefficients = np.frombuffer(coefficient_blob, dtype="<f8")
            with np.load(BytesIO(blob), allow_pickle=False) as archive:
                frames, offsets = archive["frames"], archive["offsets"]
                points, colors = archive["points"], archive["colors"]
                centers, layers = archive["centers"], archive["point_layers"]
            for frame, start, end, center in zip(
                frames, offsets[:-1], offsets[1:], centers, strict=True
            ):
                local = center + np.exp(coefficients[layers[start:end]])[:, None] * (
                    points[start:end] - center
                )
                xyz = local @ world[:3, :3].T + world[:3, 3]
                yield window, int(frame), xyz.astype(np.float32), colors[start:end]


class StreamingMapReader:
    def __init__(self, path):
        self.path = Path(path).resolve()

    @contextmanager
    def snapshot(self):
        connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        try:
            connection.execute("BEGIN")
            yield MapSnapshot(connection)
        finally:
            connection.close()

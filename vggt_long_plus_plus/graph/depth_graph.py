"""Joint local/auxiliary log-depth corrections at fixed window scales."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vggt_long_plus_plus.geometry.depth_alignment import (
    ContextKey,
    RegionEdge,
    RegionFactors,
)
from vggt_long_plus_plus.geometry.incremental_depth import RegionalDepthSystem


@dataclass(frozen=True)
class _EdgeBlock:
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    log_ratio: np.ndarray


@dataclass(frozen=True)
class DepthSnapshot:
    frames: dict[ContextKey, dict[int, slice]]
    areas: tuple[np.ndarray, ...]
    edges: dict[tuple[ContextKey, ContextKey], _EdgeBlock]
    scales: dict[ContextKey, float]


class RegionalDepthGraph:
    """Append region observations in window order."""

    def __init__(self):
        self.frames = {}
        self._areas = []
        self._size = 0
        self._edges = {}

    def snapshot(self, scales):
        edges = {
            (a, b): block
            for (a, b), block in self._edges.items()
            if a in scales and b in scales
        }
        return DepthSnapshot(self.frames.copy(), tuple(self._areas), edges, scales)

    def add_window(self, window: RegionFactors) -> None:
        frames = self.frames[window.key] = {}
        for frame, areas in window.frames.items():
            frames[frame] = slice(self._size, self._size + len(areas))
            self._size += len(areas)
        self._areas.append(np.concatenate(tuple(window.frames.values())))
        grouped: dict[tuple[ContextKey, ContextKey], list[RegionEdge]] = {}
        for edge in window.edges:
            grouped.setdefault((edge.source[0], edge.target[0]), []).append(edge)
        for key, edges in grouped.items():
            self._edges[key] = _EdgeBlock(
                np.fromiter(
                    (
                        self.frames[e.source[0]][e.source[1]].start + e.source[2] - 1
                        for e in edges
                    ),
                    dtype=np.intp,
                    count=len(edges),
                ),
                np.fromiter(
                    (
                        self.frames[e.target[0]][e.target[1]].start + e.target[2] - 1
                        for e in edges
                    ),
                    dtype=np.intp,
                    count=len(edges),
                ),
                np.fromiter(
                    (e.weight for e in edges), dtype=np.float64, count=len(edges)
                ),
                np.fromiter(
                    (e.log_ratio for e in edges), dtype=np.float64, count=len(edges)
                ),
            )


class DepthSolver:
    """Maintain the normal equations and the last solution on the mapping worker."""

    def __init__(self):
        self.system = None
        self.keys = ()
        self.frames = {}
        self.scales = None
        self.solution = None

    def _update_system(self, snapshot):
        keys = tuple(snapshot.edges)
        # Newly connected windows can activate earlier edges in the graph.
        append = self.system is not None and keys[: len(self.keys)] == self.keys
        start = len(self.frames) if append else 0
        added = snapshot.areas[start:]
        blocks = [snapshot.edges[k] for k in keys[len(self.keys) if append else 0 :]]
        if append and not added and not blocks:
            return
        areas = np.concatenate(added) if added else np.empty(0)
        source = (
            np.concatenate([b.source for b in blocks])
            if blocks
            else np.empty(0, np.intp)
        )
        target = (
            np.concatenate([b.target for b in blocks])
            if blocks
            else np.empty(0, np.intp)
        )
        weight = np.concatenate([b.weight for b in blocks]) if blocks else np.empty(0)
        if append:
            self.system.extend(areas, source, target, weight)
        else:
            self.system = RegionalDepthSystem(areas, source, target, weight)
        self.keys = keys

    def solve(self, snapshot: DepthSnapshot) -> dict[int, dict[int, np.ndarray]]:
        """Return corrections for local windows whose layer scales changed."""
        scales = snapshot.scales
        if len(self.frames) == len(snapshot.frames) and self.scales == scales:
            return {}
        self._update_system(snapshot)
        deltas = [
            block.log_ratio + scales[a] - scales[b]
            for (a, b), block in snapshot.edges.items()
        ]
        delta = np.concatenate(deltas) if deltas else np.empty(0)
        previous = self.solution
        self.solution = self.system.solve(delta, previous)
        self.frames = snapshot.frames
        self.scales = scales
        return dict(self.local_corrections(previous))

    def local_corrections(self, previous=None):
        for (kind, chunk_id), frames in self.frames.items():
            if kind != "local":
                continue
            if previous is not None:
                sections = frames.values()
                start = next(iter(sections)).start
                stop = next(reversed(sections)).stop
                if np.array_equal(self.solution[start:stop], previous[start:stop]):
                    continue
            yield (
                chunk_id,
                {
                    frame: np.concatenate(([0.0], self.solution[section]))
                    for frame, section in frames.items()
                },
            )

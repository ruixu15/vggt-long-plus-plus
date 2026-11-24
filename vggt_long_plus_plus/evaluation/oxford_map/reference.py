"""Prepare immutable, method-independent visible TLS surfaces for one camera sequence."""

import errno
import json
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from numba import njit

from ..results import atomic_json
from .geometry import (
    ALIGN_VOXEL,
    FAR,
    NEAR,
    PROTOCOL,
    VOXEL,
    coarsen,
    grid_coords,
    keys_from_points,
    voxel_indices,
)
from .io import choose_backend, load_scan, sequence_data

TILE = 4.0
BLOCK = 256
EMPTY = np.iinfo(np.uint64).max


@njit(cache=True)
def raster_cpu(xyz, ids, starts, counts, m, k, height, width, far):
    result = np.full((height, width), np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    for group in range(len(starts)):
        for j in range(starts[group], starts[group] + counts[group]):
            x, y, z = (
                np.float64(xyz[j, 0]),
                np.float64(xyz[j, 1]),
                np.float64(xyz[j, 2]),
            )
            zc = m[2, 0] * x + m[2, 1] * y + m[2, 2] * z + m[2, 3]
            if not 0 < zc <= far:
                continue
            xc = m[0, 0] * x + m[0, 1] * y + m[0, 2] * z + m[0, 3]
            yc = m[1, 0] * x + m[1, 1] * y + m[1, 2] * z + m[1, 3]
            uf, vf = (
                np.floor(k[0] * xc / zc + k[2] + 0.5),
                np.floor(k[1] * yc / zc + k[3] + 0.5),
            )
            if 0 <= uf < width and 0 <= vf < height:
                u, v = int(uf), int(vf)
                depth = np.uint64(np.float32(zc).view(np.uint32))
                packed = (depth << np.uint64(32)) | np.uint64(ids[j])
                if packed < result[v, u]:
                    result[v, u] = packed
    return result


class Raster:
    def __init__(self, xyz, intrinsics, shape, backend):
        self.k = np.asarray(intrinsics, dtype=np.float64)
        self.shape = shape
        n = len(xyz)
        keys = np.empty(n, dtype=np.int64)
        for i in range(0, n, 1_000_000):
            # The Oxford source coordinates are float32. All backends use those
            # same coordinates for both visibility and the reference cell.
            keys[i : i + 1_000_000] = keys_from_points(
                np.asarray(xyz[i : i + 1_000_000], dtype=np.float32), TILE
            )
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        self.centres = (grid_coords(keys[first]) + 0.5) * TILE
        end = np.r_[first[1:], n]
        blocks = (end - first + BLOCK - 1) // BLOCK
        self.block_tiles = np.repeat(np.arange(len(first), dtype=np.int32), blocks)
        in_tile = np.arange(blocks.sum()) - np.repeat(
            np.cumsum(blocks) - blocks, blocks
        )
        self.starts = (first[self.block_tiles] + BLOCK * in_tile).astype(np.int32)
        self.counts = np.minimum(BLOCK, end[self.block_tiles] - self.starts).astype(
            np.int32
        )
        del keys
        ordered = np.ascontiguousarray(xyz[order], dtype=np.float32)
        ids = order.astype(np.int32)
        self.device = None
        if backend == "cuda":
            from .cuda import Projector

            self.device = Projector(ordered, ids, self.k, shape)
        else:
            self.xyz, self.ids = ordered, ids

    def image(self, camera_to_world):
        h, w = self.shape
        fx, fy, cx, cy = self.k
        matrix = np.ascontiguousarray(np.linalg.inv(camera_to_world)[:3])
        a, b, c = matrix
        planes = np.array(
            [
                fx * a + (cx + 0.5) * c,
                -fx * a + (w - 0.5 - cx) * c,
                fy * b + (cy + 0.5) * c,
                -fy * b + (h - 0.5 - cy) * c,
                c,
                -c,
            ]
        )
        planes[5, 3] += FAR
        margin = TILE * 0.5 * np.abs(planes[:, :3]).sum(axis=1) + 1e-6
        visible = np.all(
            self.centres @ planes[:, :3].T + planes[:, 3] + margin >= 0, axis=1
        )
        keep = visible[self.block_tiles]
        starts, counts = self.starts[keep], self.counts[keep]
        if self.device is not None:
            return self.device(starts, counts, matrix, FAR)
        return raster_cpu(self.xyz, self.ids, starts, counts, matrix, self.k, h, w, FAR)


def front_surface(buffer, calibrated):
    hit = (buffer != EMPTY) & calibrated
    depth = (buffer >> np.uint64(32)).astype(np.uint32).view(np.float32)
    depth[~hit] = np.inf
    padded = np.pad(depth, 1, constant_values=np.inf)
    # Discard a far hit bracketed by closer returns on opposite sides. Keep normal
    # one-sided silhouettes. A genuine subpixel opening can also be excluded.
    surround = np.minimum(
        np.maximum(padded[1:-1, :-2], padded[1:-1, 2:]),
        np.maximum(padded[:-2, 1:-1], padded[2:, 1:-1]),
    )
    too_near = hit & (depth < np.float32(NEAR))
    mask = hit & ~too_near & (depth <= surround + 0.05)
    ids = (buffer & np.uint64(0xFFFFFFFF)).astype(np.int32)
    return ids, mask, int(np.count_nonzero(too_near))


def build_files(path, identity, scan, raster, ids, poses, calibrated):
    visits = np.zeros(len(scan), dtype=np.uint32)
    masks = np.lib.format.open_memmap(
        path / "masks.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(ids), (calibrated.size + 7) // 8),
    )
    observed = np.empty(len(ids), dtype=np.int64)
    near_count = 0
    with (path / "ray_ids.bin").open("wb") as hits:
        for i, pose in enumerate(poses):
            point_ids, valid, near = front_surface(raster.image(pose), calibrated)
            selected = point_ids[valid]
            # Each survey point projects to at most one pixel in this image.
            visits[selected] += 1
            selected.astype("<i4", copy=False).tofile(hits)
            masks[i] = np.packbits(valid.ravel())
            observed[i] = len(selected)
            near_count += near
    del masks
    seen = visits != 0
    if not seen.any():
        raise ValueError(
            "No reference surface is visible from these poses and calibration"
        )
    xyz = np.asarray(scan[seen], dtype=np.float32)
    np.save(path / "points.npy", xyz)
    # Pack observations against the visible subset of the survey, in frame/raster order.
    compact = np.cumsum(seen, dtype=np.int32) - 1
    hits = np.memmap(path / "ray_ids.bin", dtype="<i4", mode="r+")
    for start in range(0, len(hits), 1_000_000):
        block = hits[start : start + 1_000_000]
        block[:] = compact[block]
    hits.flush()
    del hits, block, compact
    _, indices = voxel_indices(xyz, VOXEL)
    np.save(path / "surface_ids.npy", indices.astype(np.int32))
    # Each observed alignment voxel has total weight one for a dense submission.
    _, bins = np.unique(keys_from_points(xyz, ALIGN_VOXEL), return_inverse=True)
    count = np.bincount(bins, weights=visits[seen])
    np.save(path / "fit_weights.npy", 1.0 / count[bins])
    np.savez(path / "frames.npz", ids=ids, poses=poses, observed_rays=observed)
    manifest = {
        "identity": identity,
        "reference_id": uuid4().hex,
        "frames": len(ids),
        "height": calibrated.shape[0],
        "width": calibrated.shape[1],
        "visible_cells": len(indices),
        "visible_rays": int(observed.sum()),
        "too_near_first_returns": near_count,
        "empty_reference_frames": int((observed == 0).sum()),
    }
    atomic_json(path / "reference.json", manifest)
    return manifest


def read_manifest(directory):
    return json.loads((Path(directory) / "reference.json").read_text(encoding="utf-8"))


class Reference:
    """One sequence's visible survey, shared by all methods evaluated against it."""

    def __init__(self, directory):
        self.path = Path(directory)
        self.manifest = read_manifest(self.path)
        self.id = self.manifest["reference_id"]
        self.shape = (self.manifest["height"], self.manifest["width"])
        with np.load(self.path / "frames.npz", allow_pickle=False) as frames:
            self.ids = frames["ids"]
            self.poses = frames["poses"]
            self.observed = frames["observed_rays"]
        self.points = np.load(self.path / "points.npy", mmap_mode="r")
        self.weights = np.load(self.path / "fit_weights.npy", mmap_mode="r")
        self.surface_ids = np.load(self.path / "surface_ids.npy", mmap_mode="r")
        self.ray_ids = np.memmap(self.path / "ray_ids.bin", dtype="<i4", mode="r")
        self.offsets = np.r_[0, np.cumsum(self.observed, dtype=np.int64)]
        self.masks = np.load(self.path / "masks.npy", mmap_mode="r")

    @cached_property
    def surface(self):
        return self.points[self.surface_ids]

    @cached_property
    def icp_surface(self):
        return coarsen(self.surface)

    def hits(self, position):
        return self.ray_ids[self.offsets[position] : self.offsets[position + 1]]

    def mask(self, position):
        height, width = self.shape
        bits = np.unpackbits(self.masks[position], count=height * width)
        return bits.view(np.bool_).reshape(self.shape)


def prepare(sequence_dir, calibration, scan_path, output, backend="auto"):
    """Build the visible-surface reference for one rectified sequence."""
    sequence, output = Path(sequence_dir), Path(output)

    def existing_reference():
        manifest = read_manifest(output)
        identity = manifest["identity"]
        if (
            identity["sequence"] != sequence.name
            or identity["survey"] != Path(scan_path).name
        ):
            raise ValueError(
                f"{output} already contains a reference for another sequence or survey"
            )
        return manifest

    if (output / "reference.json").is_file():
        return existing_reference()
    ids, poses, k, calibrated = sequence_data(sequence, Path(calibration))
    scan = load_scan(scan_path)
    raster = Raster(scan, k, calibrated.shape, choose_backend(backend))
    identity = {
        "protocol": PROTOCOL,
        "sequence": sequence.name,
        "survey": Path(scan_path).name,
        "intrinsics_grid": k.tolist(),
        "voxel_m": VOXEL,
        "depth_range_m": [NEAR, FAR],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".reference-") as temporary:
        stage = Path(temporary) / "reference"
        stage.mkdir()
        manifest = build_files(stage, identity, scan, raster, ids, poses, calibrated)
        try:
            stage.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return existing_reference()
    return manifest

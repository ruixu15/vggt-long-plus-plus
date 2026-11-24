"""Evaluate final per-frame XYZ in the method's world frame, without accessing the model."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from ..inputs import uses_local_chunks
from .alignment import PointPairs, rigid_icp, transform
from .geometry import (
    ALIGN_VOXEL,
    ICP_ITERATIONS,
    ICP_MOTION_TOL,
    ICP_RADIUS,
    PRIMARY_METRICS,
    PROTOCOL,
    THRESHOLDS,
    VOXEL,
    VoxelMap,
    coarsen,
)
from .io import choose_backend
from .metrics import surface_metrics


@lru_cache(maxsize=32)
def _native_pixel_centres(reference_length, native_length):
    # Nearest native pixel centre. An exact tie selects the larger index.
    return (
        (2 * np.arange(reference_length) + 1) * native_length // (2 * reference_length)
    )


def on_reference_grid(points, shape, mask=None):
    """Sample an organized native pointmap at reference pixel centres, in raster order."""
    points = np.asarray(points)
    if points.ndim != 3 or points.shape[-1] != 3 or 0 in points.shape:
        raise ValueError(f"Expected an H x W x 3 pointmap, got shape {points.shape}")
    if points.shape[:2] == shape:
        return points if mask is None else points[mask]
    rows = _native_pixel_centres(shape[0], points.shape[0])
    cols = _native_pixel_centres(shape[1], points.shape[1])
    if mask is None:
        return points[rows[:, None], cols]
    y, x = np.nonzero(mask)
    return points[rows[y], cols[x]]


def matched_points(points, mask, camera):
    xyz = np.asarray(on_reference_grid(points, mask.shape, mask), dtype=np.float64)
    valid = np.isfinite(xyz).all(axis=1)
    valid &= np.einsum("ij,j->i", xyz - camera[:3, 3], camera[:3, 2]) > 0
    return xyz[valid], valid


def evaluate(
    reference,
    sequence,
    frame_ids,
    cameras,
    pointmaps,
    *,
    track,
    method,
    backend="auto",
    workers=1,
    scratch_dir=None,
):
    """Pointmaps yields (integer RGB frame ID, final world-space H x W x 3 array) once per frame."""
    expected = reference.manifest["identity"]["sequence"]
    if sequence != expected:
        raise ValueError(
            f"Reference is for {expected!r}, prediction is for {sequence!r}"
        )
    backend = choose_backend(backend)
    cameras_by_id = dict(zip(frame_ids, np.asarray(cameras, dtype=np.float64)))
    positions = {frame: i for i, frame in enumerate(reference.ids)}
    if not positions.keys() <= cameras_by_id.keys():
        raise ValueError("The prediction is missing camera poses for reference frames")
    counts = {}
    pairs = PointPairs()
    similarity = rigid = None
    icp = None
    predicted = np.empty((0, 3), dtype=np.float32)
    # A prediction iterator may reconstruct on demand. Spool only accepted XYZ
    # so a fitted scale never requires a second inference pass.
    with TemporaryFile(dir=scratch_dir) as spool:
        for frame, values in pointmaps:
            i = positions.pop(frame)
            xyz, valid = matched_points(values, reference.mask(i), cameras_by_id[frame])
            ids = reference.hits(i)[valid]
            pairs.add(xyz, reference.points[ids], reference.weights[ids])
            xyz.tofile(spool)
            counts[frame] = len(xyz)
        rays = np.array([counts[frame] for frame in reference.ids], dtype=np.int64)
        if pairs.count:
            try:
                similarity = pairs.fit(scale=True)
            except ValueError:
                status = "degenerate_alignment"
            else:
                status = "ok"
                bank = VoxelMap(VOXEL)
                spool.seek(0)
                while (
                    block := np.fromfile(spool, dtype=np.float64, count=3 * 2_000_000)
                ).size:
                    bank.add(transform(block.reshape(-1, 3), similarity))
                predicted = bank.finish()
        else:
            status = "empty_prediction"
    target = None
    if similarity is not None:
        target = reference.surface
        rigid, icp = rigid_icp(
            coarsen(predicted), reference.icp_surface, backend, workers
        )
    metrics = surface_metrics(predicted, target, rigid, backend, workers)
    total = int(reference.observed.sum())
    return {
        "protocol": PROTOCOL,
        "reference_id": reference.id,
        "sequence": sequence,
        "track": track,
        "method": method,
        "status": status,
        "frames": len(reference.ids),
        "frames_with_scored_predictions": int(np.count_nonzero(rays)),
        "reference_rays": total,
        "predicted_rays": int(rays.sum()),
        "ray_coverage_pct": float(100 * rays.sum() / total),
        "predicted_cells": len(predicted),
        "reference_cells": len(reference.surface_ids),
        "voxel_m": VOXEL,
        "primary_metrics": list(PRIMARY_METRICS),
        "f1_thresholds_m": list(THRESHOLDS),
        "alignment_voxel_m": ALIGN_VOXEL,
        "icp_max_distance_m": ICP_RADIUS,
        "icp_max_iterations": ICP_ITERATIONS,
        "icp_motion_tolerance_m": ICP_MOTION_TOL,
        "point_sim3": similarity.tolist() if similarity is not None else None,
        "icp_se3": rigid.tolist() if rigid is not None else None,
        "map_sim3": (rigid @ similarity).tolist() if rigid is not None else None,
        "icp": icp,
        "metrics": metrics,
        "backend": backend,
    }


def evaluate_run(reference, run, *, backend, workers, scratch_dir=None):
    from ...storage.world import WorldPointmaps

    maps = WorldPointmaps(run, frame_ids=reference.ids)
    return evaluate(
        reference,
        maps.sequence,
        maps.ids,
        maps.poses,
        maps,
        track="dense",
        method="VGGT-Long++",
        backend=backend,
        workers=workers,
        scratch_dir=scratch_dir,
    )


def evaluate_directory(reference, directory, *, backend, workers, scratch_dir=None):
    directory = Path(directory)
    if uses_local_chunks(directory, "oxford_spires"):
        return evaluate_run(
            reference,
            directory,
            backend=backend,
            workers=workers,
            scratch_dir=scratch_dir,
        )
    trajectory = directory / "trajectory.npz"
    with np.load(trajectory, allow_pickle=False) as f:
        missing = {"sequence", "track", "method", "frame_ids", "poses"}.difference(
            f.files
        )
        if missing:
            raise ValueError(
                f"{trajectory} is missing fields: {', '.join(sorted(missing))}"
            )
        sequence = str(f["sequence"].item())
        track = str(f["track"].item())
        method = str(f["method"].item())
        ids, poses = f["frame_ids"], f["poses"]
    files = {int(path.stem): path for path in (directory / "points").glob("*.npy")}
    missing_frames = set(reference.ids).difference(files)
    if missing_frames:
        raise ValueError(
            f"{directory}/points is missing a pointmap for frame {min(missing_frames)}"
        )
    frames = (
        (frame, np.load(files[frame], allow_pickle=False, mmap_mode="r"))
        for frame in reference.ids
    )
    return evaluate(
        reference,
        sequence,
        ids,
        poses,
        frames,
        track=track,
        method=method,
        backend=backend,
        workers=workers,
        scratch_dir=scratch_dir,
    )

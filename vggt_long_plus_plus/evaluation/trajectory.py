"""Evaluate camera-to-world trajectories against benchmark ground truth."""

from pathlib import Path

import numpy as np

from ..config import load_config
from .evo_metrics import trajectory_metrics


def load_poses(path, dtype=np.float64):
    rows = np.loadtxt(path, dtype=np.float64, ndmin=2).astype(dtype, copy=False)
    if rows.shape[1] == 16:
        return rows.reshape(-1, 4, 4)
    if rows.shape[1] != 12:
        raise ValueError(f"{path}: expected 12 or 16 pose entries per row")
    poses = np.tile(np.eye(4, dtype=dtype), (len(rows), 1, 1))
    poses[:, :3] = rows.reshape(-1, 3, 4)
    return poses


def ground_truth(root, benchmark, sequence):
    if benchmark == "kitti":
        path = root / "poses" / f"{sequence}.txt"
    else:
        path = (
            root
            / sequence
            / ("poses_c2w.txt" if benchmark == "oxford_spires" else "ground_truth.txt")
        )
    return load_poses(path, np.float32)


def score_trajectory(benchmark, sequence, run, data_root=None):
    root = data_root or Path(load_config(benchmark)["dataset"]["root"])
    predicted = load_poses(run / "trajectory.txt")
    reference = ground_truth(root, benchmark, sequence)
    return {"sequence": sequence, **trajectory_metrics(predicted, reference)}

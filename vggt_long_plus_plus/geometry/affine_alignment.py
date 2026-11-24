"""Shared-camera calibration biases lifted to whole-window affine corrections."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import rq
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class CalibratedChunk:
    key: tuple[str, int]
    frame_ids: tuple[int, ...]
    intrinsics: np.ndarray  # Pixel centers in a normalized image rectangle.

    @classmethod
    def from_output(cls, key, output, frame_ids=None):
        return cls.from_intrinsics(
            key,
            output.frame_ids if frame_ids is None else frame_ids,
            np.stack([output.intrinsics[f] for f in output.frame_ids]),
            output.depth[output.anchor_frame_id].shape[:2],
        )

    @classmethod
    def from_intrinsics(cls, key, frame_ids, intrinsics, image_size):
        height, width = image_size
        intrinsics = np.asarray(intrinsics, dtype=np.float64).copy()
        # align_corners=False resizes pixel centers as (u + 0.5) / width.
        intrinsics[:, :2, 2] += 0.5
        intrinsics[:, 0] /= width
        intrinsics[:, 1] /= height
        return cls(key, tuple(frame_ids), intrinsics)


class CalibrationGraph:
    """Incremental shared-image factors with conditioned local solves."""

    def __init__(self):
        self.windows, self.features, self.edges, self.targets = [], [], [], []
        self.occurrences = defaultdict(list)
        self.incident = defaultdict(list)
        self.state = np.empty((0, 4))
        self.shared_cameras = 0

    def add(self, window):
        index = len(self.windows)
        feature = np.c_[
            np.log(window.intrinsics[:, 0, 0]),
            np.log(window.intrinsics[:, 1, 1]),
            window.intrinsics[:, :2, 2],
        ]
        pairs = defaultdict(list)
        for slot, frame in enumerate(window.frame_ids):
            for other, previous in self.occurrences[frame]:
                pairs[other].append((previous, slot))
        for other, shared in pairs.items():
            first, second = np.asarray(shared).T
            edge = len(self.edges)
            self.incident[other].append(edge)
            self.incident[index].append(edge)
            self.edges.append((other, index))
            self.targets.append(
                np.median(self.features[other][first] - feature[second], axis=0)
            )
            self.shared_cameras += len(shared)
        for slot, frame in enumerate(window.frame_ids):
            self.occurrences[frame].append((index, slot))
        self.windows.append(window)
        self.features.append(feature)
        self.state = np.vstack((self.state, np.zeros(4)))
        return {index, *pairs}

    def solve(self, active=None):
        edge_ids = (
            range(len(self.edges))
            if active is None
            else sorted({edge for index in active for edge in self.incident[index]})
        )
        active = list(range(len(self.windows))) if active is None else sorted(active)
        offsets = {index: column for column, index in enumerate(active)}
        pairs = np.asarray([self.edges[i] for i in edge_ids], dtype=int).reshape(-1, 2)
        columns = np.fromiter(
            (offsets.get(index, -1) for index in pairs.ravel()), dtype=int
        )
        selected = columns >= 0
        incidence = sparse.coo_matrix(
            (
                np.tile([-1.0, 1.0], len(pairs))[selected],
                (
                    np.repeat(np.arange(len(pairs)), 2)[selected],
                    columns[selected],
                ),
            ),
            shape=(len(pairs), len(active)),
        ).tocsr()
        target = np.asarray([self.targets[i] for i in edge_ids]).reshape(-1, 4)
        residual = target - (self.state[pairs[:, 1]] - self.state[pairs[:, 0]])
        prior = np.array(
            [self.windows[i].key[0] == "local" for i in active], dtype=float
        )
        # Solve increments around the current state; boundary nodes keep their values.
        delta = spsolve(
            (incidence.T @ incidence + sparse.diags(prior)).tocsc(),
            incidence.T @ residual - prior[:, None] * self.state[active],
        ).reshape(-1, 4)
        self.state[active] += delta
        return {self.windows[index].key: self.state[index] for index in active}

    def diagnostics(self):
        target = np.asarray(self.targets).reshape(-1, 4)
        pair = np.asarray(self.edges, dtype=int).reshape(-1, 2)
        residual = self.state[pair[:, 1]] - self.state[pair[:, 0]] - target
        local = self.state[[w.key[0] == "local" for w in self.windows]]
        return {
            "num_windows": len(self.windows),
            "num_window_pairs": len(pair),
            "num_shared_cameras": self.shared_cameras,
            "cost_before": float(np.sum(target**2)),
            "cost_after": float(np.sum(residual**2) + np.sum(local**2)),
            "max_local_log_focal_correction": float(np.max(np.abs(local[:, :2]))),
        }


def calibration_affine(poses, intrinsics, correction):
    """Lift a window's calibration correction into its common 3-D coordinates.

    K_corrected^-1 K_raw maps rays to the corrected calibration. Conjugating
    through each camera rotation and averaging gives one affine linear map
    for the whole window, about the mean camera center. Points and cameras
    share this transform, preserving within-window projections.
    """
    corrected = intrinsics.copy()
    corrected[:, 0, 0] *= np.exp(correction[0])
    corrected[:, 1, 1] *= np.exp(correction[1])
    corrected[:, :2, 2] += correction[2:]
    rotations = np.asarray(poses[:, :3, :3], dtype=np.float64)
    rotations = rotations / np.cbrt(np.linalg.det(rotations))[:, None, None]
    linear = (
        rotations
        @ np.linalg.solve(corrected, intrinsics)
        @ rotations.transpose(0, 2, 1)
    ).mean(axis=0)
    origin = poses[:, :3, 3].mean(axis=0)
    transform = np.eye(4)
    transform[:3, :3] = linear
    transform[:3, 3] = origin - linear @ origin
    return transform


def aligned_camera(intrinsic, camera_to_world):
    """Recover pinhole intrinsics and a rigid camera pose from K [I|0] H^-1."""
    projection = np.linalg.solve(camera_to_world[:3, :3].T, intrinsic.T).T
    calibration, rotation = rq(projection)
    signs = np.sign(np.diag(calibration))
    calibration *= signs[None, :]
    rotation *= signs[:, None]
    pose = np.eye(4)
    pose[:3, :3] = rotation.T
    pose[:3, 3] = camera_to_world[:3, 3]
    return calibration / calibration[2, 2], pose

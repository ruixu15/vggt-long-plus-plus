from __future__ import annotations

import numpy as np
from numba import njit

from .scale_measurement import confidence_mask


@njit(cache=True, nogil=True)
def _backproject_valid(
    depth: np.ndarray, valid: np.ndarray, inverse_intrinsic: np.ndarray
) -> np.ndarray:
    """Fuse pixel generation, backprojection and compaction into one pass."""
    points = np.empty((np.count_nonzero(valid), 3), dtype=np.float32)
    position = 0
    for row in range(depth.shape[0]):
        for column in range(depth.shape[1]):
            if valid[row, column]:
                for axis in range(3):
                    ray = (
                        inverse_intrinsic[axis, 0] * np.float32(column)
                        + inverse_intrinsic[axis, 1] * np.float32(row)
                        + inverse_intrinsic[axis, 2]
                    )
                    points[position, axis] = ray * depth[row, column]
                position += 1
    return points


def camera_points_from_depth(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    confidence: np.ndarray,
    confidence_threshold_ratio: float = 0.1,
) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    confidence = np.asarray(confidence, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if confidence.ndim == 3 and confidence.shape[-1] == 1:
        confidence = confidence[..., 0]

    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & confidence_mask(confidence, confidence_threshold_ratio)
    )
    inverse_intrinsic = np.linalg.inv(
        np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    )
    return _backproject_valid(depth, valid, inverse_intrinsic)


@njit(cache=True, nogil=True)
def _angular_parallax_score(
    points: np.ndarray,
    point_norm_sq: np.ndarray,
    candidate_center: np.ndarray,
) -> float:
    angles = np.empty(points.shape[0], dtype=points.dtype)
    center_x, center_y, center_z = candidate_center
    for index in range(points.shape[0]):
        point_x, point_y, point_z = points[index]
        dot = point_norm_sq[index] - (
            point_x * center_x + point_y * center_y + point_z * center_z
        )
        cross_x = point_y * center_z - point_z * center_y
        cross_y = point_z * center_x - point_x * center_z
        cross_z = point_x * center_y - point_y * center_x
        cross_norm = np.sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z)
        angles[index] = np.arctan2(cross_norm, dot)
    return np.median(angles)


def angular_parallax_score(
    points: np.ndarray,
    point_norm_sq: np.ndarray,
    candidate_center: np.ndarray,
) -> float:
    points = np.asarray(points)
    candidate_center = np.asarray(candidate_center, dtype=points.dtype)
    return float(_angular_parallax_score(points, point_norm_sq, candidate_center))

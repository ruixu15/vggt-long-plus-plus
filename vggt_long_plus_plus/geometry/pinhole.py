"""Pinhole geometry shared by compact model output and persisted maps."""

from __future__ import annotations

import numpy as np
from numba import njit


def depth_map(depth):
    """View a scalar depth prediction on its two-dimensional pixel grid."""
    depth = np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return depth


def camera_points(depth, intrinsic, *, flat_indices=None):
    depth = depth_map(depth)
    height, width = depth.shape
    if flat_indices is None:
        u, v = np.arange(width), np.arange(height)[:, None]
        z = depth
    else:
        flat_indices = np.asarray(flat_indices, dtype=np.intp).reshape(-1)
        v, u = np.divmod(flat_indices, width)
        z = depth.reshape(-1)[flat_indices]
    return np.stack(
        (
            (u - intrinsic[0, 2]) * z / intrinsic[0, 0],
            (v - intrinsic[1, 2]) * z / intrinsic[1, 1],
            z,
        ),
        axis=-1,
    ).astype(np.float32)


@njit(cache=True, nogil=True)
def _point_validity(depth, fx, fy, cx, cy):
    """Check float32 camera coordinates in one pass over the depth grid."""
    valid = np.empty(depth.shape, dtype=np.bool_)
    for row in range(depth.shape[0]):
        for column in range(depth.shape[1]):
            depth_value = depth[row, column]
            x = np.float32((column - cx) * depth_value / fx)
            y = np.float32((row - cy) * depth_value / fy)
            z = np.float32(depth_value)
            valid[row, column] = (
                np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and z > 0
            )
    return valid


class PinholeCamera:
    """Zero-skew camera whose depth uses the enclosing window's length unit."""

    def __init__(self, intrinsic, pose):
        self.intrinsic = np.asarray(intrinsic, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float64)
        scale = np.cbrt(np.linalg.det(pose[:3, :3]))
        self.rotation = pose[:3, :3] / scale
        self.translation = pose[:3, 3]
        self.finite_pose = bool(np.isfinite(pose).all())

    def validity(self, depth):
        depth = depth_map(depth)
        if not self.finite_pose:
            return np.zeros(depth.shape, dtype=bool)
        k = self.intrinsic
        return _point_validity(depth, k[0, 0], k[1, 1], k[0, 2], k[1, 2])

    def world_points(self, depth, *, flat_indices=None):
        points = camera_points(depth, self.intrinsic, flat_indices=flat_indices)
        return points @ self.rotation.T + self.translation


def world_points(depth, intrinsic, pose, *, flat_indices=None):
    return PinholeCamera(intrinsic, pose).world_points(depth, flat_indices=flat_indices)

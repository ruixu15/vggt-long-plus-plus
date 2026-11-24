from __future__ import annotations

import numpy as np
from numba import njit

from .sim3 import Sim3


@njit(inline="always")
def _norm3(value):
    return np.sqrt(value[0] ** 2 + value[1] ** 2 + value[2] ** 2)


@njit(inline="always")
def _median_gradient(points, x, y, z):
    gx = gy = gz = inverse_distance = 0.0
    coincident = 0
    for point in points:
        dx, dy, dz = point[0] - x, point[1] - y, point[2] - z
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        if length <= 1e-12:
            coincident += 1
        else:
            gx += dx / length
            gy += dy / length
            gz += dz / length
            inverse_distance += 1.0 / length
    return gx, gy, gz, inverse_distance, coincident


@njit(cache=True, nogil=True)
def _geometric_median(points):
    """Minimize the sum of Euclidean distances by modified Weiszfeld steps.

    Centering and normalization make the stopping tolerance independent of
    the coordinate origin and scale. The subgradient test also solves cases
    whose optimum coincides with an observation (Vardi and Zhang, 2000).
    """
    origin = np.zeros(3)
    for point in points:
        origin += point
    origin /= len(points)
    centered = points - origin
    spread = 0.0
    for point in centered:
        spread = max(spread, _norm3(point))
    if spread == 0.0:
        return origin
    centered /= spread

    for point in centered:
        gx, gy, gz, _, coincident = _median_gradient(
            centered, point[0], point[1], point[2]
        )
        if np.sqrt(gx * gx + gy * gy + gz * gz) < coincident:
            return origin + spread * point

    x = y = z = 0.0
    for _ in range(256):
        gx, gy, gz, inverse_distance, coincident = _median_gradient(centered, x, y, z)
        norm = np.sqrt(gx * gx + gy * gy + gz * gz)
        if norm <= coincident:
            break
        factor = (1.0 - coincident / norm) / inverse_distance
        x += factor * gx
        y += factor * gy
        z += factor * gz
        if factor * norm <= 1e-10:
            break
    return origin + spread * np.array([x, y, z])


def _shared_camera_rotation(source, target):
    relative_rotations = np.stack(
        [
            Sim3.from_matrix(b).rotation @ Sim3.from_matrix(a).rotation.T
            for a, b in zip(source, target)
        ]
    )
    left, _, right = np.linalg.svd(relative_rotations.sum(axis=0))
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    return rotation


def camera_registration(source_poses, target_poses, scale, *, previous=None) -> Sim3:
    """Register shared cameras, reusing their rotation when only the scale changes."""
    if previous is not None and previous.scale == scale:
        return previous
    source = np.asarray(source_poses, dtype=np.float64).reshape(-1, 4, 4)
    target = np.asarray(target_poses, dtype=np.float64).reshape(-1, 4, 4)
    rotation = (
        previous.rotation
        if previous is not None
        else _shared_camera_rotation(source, target)
    )
    scaled_rotation = scale * rotation
    translations = np.stack(
        [b - scaled_rotation @ a for a, b in zip(source[:, :3, 3], target[:, :3, 3])]
    )
    return Sim3(scale, rotation, _geometric_median(translations))

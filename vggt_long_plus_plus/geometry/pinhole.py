import numpy as np
from numba import njit


@njit(inline="always")
def _unproject(z, k, u, v):
    x = np.float32((u - k[0, 2]) * z / k[0, 0])
    y = np.float32((v - k[1, 2]) * z / k[1, 1])
    z = np.float32(z)
    valid = z > 0 and np.isfinite(z) and np.isfinite(x) and np.isfinite(y)
    return x, y, z, valid


@njit(cache=True, nogil=True)
def _validity(depth, k):
    valid = np.empty(depth.shape, dtype=np.bool_)
    for v in range(depth.shape[0]):
        for u in range(depth.shape[1]):
            valid[v, u] = _unproject(depth[v, u], k, u, v)[3]
    return valid


@njit(cache=True, nogil=True)
def _project(depth, k, linear, center, pixels, labels, scales):
    count = depth.size if pixels is None else len(pixels)
    points = np.empty((count, 3), dtype=np.float64)
    for i in range(count):
        pixel = i if pixels is None else pixels[i]
        v, u = divmod(pixel, depth.shape[1])
        x, y, z, valid = _unproject(depth[v, u], k, u, v)
        scale = scales[labels[v, u]] if labels is not None else 1.0
        for j in range(3):
            delta = linear[j, 0] * x + linear[j, 1] * y + linear[j, 2] * z
            points[i, j] = center[j] + scale * delta if valid else np.nan
    return points


class DepthMap:
    """A pinhole depth grid with per-region scale corrections."""

    def __init__(self, depth, intrinsic, pose, layer):
        self.depth = depth
        self.intrinsic = np.asarray(intrinsic, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float64)
        self.rotation = pose[:3, :3] / np.cbrt(np.linalg.det(pose[:3, :3]))
        self.center = pose[:3, 3]
        self.layer = layer

    def validity(self):
        if not (np.isfinite(self.rotation).all() and np.isfinite(self.center).all()):
            return np.zeros(self.depth.shape, dtype=bool)
        return _validity(self.depth, self.intrinsic)

    def world_points(self, pixels=None, *, transform=None, corrected=True):
        linear, center = self.rotation, self.center
        if transform is not None:
            linear = transform[:3, :3] @ linear
            center = transform[:3, :3] @ center + transform[:3, 3]
        labels = scales = None
        if corrected and self.layer is not None:
            labels = self.layer.labels
            scales = np.exp(self.layer.log_scales)
        points = _project(
            self.depth, self.intrinsic, linear, center, pixels, labels, scales
        )
        return points.reshape(*self.depth.shape, 3) if pixels is None else points

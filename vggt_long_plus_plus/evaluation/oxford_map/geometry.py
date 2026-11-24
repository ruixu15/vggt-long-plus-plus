"""Spatial grids and streaming selection of measured surface representatives."""

import numpy as np
from numba import njit

PROTOCOL = "oxford-visible-surface/2.0"
WIDTH, HEIGHT = 518, 392
VOXEL = 0.02
ALIGN_VOXEL = 0.10
ICP_RADIUS = 0.50
ICP_ITERATIONS = 200
ICP_MOTION_TOL = VOXEL / 20
NEAR, FAR = 0.1, 200.0
THRESHOLDS = (0.05, 0.10, 4.0)
PRIMARY_METRICS = ("f1_400cm_pct", "chamfer_m")
BIAS = 1 << 20
MASK = 2 * BIAS - 1
BATCH = 500_000


@njit(cache=True)
def cell_key(x, y, z, step):
    a, b, c = np.floor(x / step), np.floor(y / step), np.floor(z / step)
    if not (-BIAS <= a < BIAS and -BIAS <= b < BIAS and -BIAS <= c < BIAS):
        raise ValueError(
            "A non-finite point or voxel coordinate exceeded the supported grid"
        )
    return ((int(a) + BIAS) << 42) | ((int(b) + BIAS) << 21) | (int(c) + BIAS)


@njit(cache=True)
def _pack(points, step):
    result = np.empty(len(points), np.int64)
    for i in range(len(points)):
        result[i] = cell_key(
            np.float64(points[i, 0]),
            np.float64(points[i, 1]),
            np.float64(points[i, 2]),
            step,
        )
    return result


def keys_from_points(points, step=VOXEL):
    """Signed 21-bit cells on each axis, with the TLS origin fixed at zero."""
    return _pack(np.asarray(points), step)


def grid_coords(keys):
    return np.column_stack((keys >> 42, (keys >> 21) & MASK, keys & MASK)) - BIAS


@njit(cache=True)
def _better(p, q, key, step):
    # Closest measured point to the voxel centre, with XYZ as a stable tiebreak.
    dp = dq = 0.0
    for axis in range(3):
        centre = (((key >> (42 - 21 * axis)) & MASK) - BIAS + 0.5) * step
        dp += (np.float64(p[axis]) - centre) ** 2
        dq += (np.float64(q[axis]) - centre) ** 2
    if dp != dq:
        return dp < dq
    for axis in range(3):
        if p[axis] != q[axis]:
            return p[axis] < q[axis]
    return False


@njit(cache=True)
def _winners(keys, points, order, step):
    winner = np.empty(len(order), dtype=np.int64)
    n = 0
    for i in order:
        if n == 0 or keys[i] != keys[winner[n - 1]]:
            winner[n] = i
            n += 1
        elif _better(points[i], points[winner[n - 1]], keys[i], step):
            winner[n - 1] = i
    return winner[:n].copy()


def voxel_indices(points, step):
    keys = keys_from_points(points, step)
    winners = _winners(keys, points, np.argsort(keys, kind="stable"), step)
    return keys[winners], winners


@njit(cache=True)
def _merge(ka, a, kb, b, step):
    keys = np.empty(len(ka) + len(kb), np.int64)
    xyz = np.empty((len(keys), 3), np.float32)
    i = j = n = 0
    while i < len(ka) and j < len(kb):
        if ka[i] < kb[j]:
            keys[n], xyz[n] = ka[i], a[i]
            i += 1
        elif kb[j] < ka[i]:
            keys[n], xyz[n] = kb[j], b[j]
            j += 1
        else:
            keys[n] = ka[i]
            xyz[n] = a[i] if _better(a[i], b[j], ka[i], step) else b[j]
            i += 1
            j += 1
        n += 1
    if i < len(ka):
        tail = len(ka) - i
        keys[n : n + tail], xyz[n : n + tail] = ka[i:], a[i:]
        n += tail
    if j < len(kb):
        tail = len(kb) - j
        keys[n : n + tail], xyz[n : n + tail] = kb[j:], b[j:]
        n += tail
    return keys[:n], xyz[:n]


class VoxelMap:
    """Stream one representative per occupied cell, independent of batch order."""

    def __init__(self, step):
        self.step = step
        self.levels = []

    def add(self, points):
        points = np.asarray(points, dtype=np.float32)
        keys, idx = voxel_indices(points, self.step)
        current = keys, points[idx]
        for i, previous in enumerate(self.levels):
            if previous is None:
                self.levels[i] = current
                return
            current = _merge(*previous, *current, self.step)
            self.levels[i] = None
        self.levels.append(current)

    def finish(self):
        current = None
        for i, run in enumerate(self.levels):
            if run is not None:
                current = run if current is None else _merge(*run, *current, self.step)
                self.levels[i] = None
        return current[1] if current is not None else np.empty((0, 3), np.float32)


def coarsen(points):
    """Select the 10 cm ICP representatives from the 2 cm scoring surface."""
    bank = VoxelMap(ALIGN_VOXEL)
    for start in range(0, len(points), 2_000_000):
        bank.add(points[start : start + 2_000_000])
    return bank.finish()

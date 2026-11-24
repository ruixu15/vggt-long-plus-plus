"""One paired-point similarity followed by one fixed-scale whole-map ICP."""

import numpy as np
from scipy.spatial import cKDTree

from .geometry import BATCH, ICP_ITERATIONS, ICP_MOTION_TOL, ICP_RADIUS


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


class PointPairs:
    """Weighted, centred Umeyama sufficient statistics, merged one batch at a time."""

    def __init__(self):
        self.weight = self.energy = 0.0
        self.source = np.zeros(3)
        self.target = np.zeros(3)
        self.cov = np.zeros((3, 3))
        self.count = 0

    def add(self, x, y, weights=None, *, xp=np):
        if not len(x):
            return
        x, y = xp.asarray(x, dtype=xp.float64), xp.asarray(y, dtype=xp.float64)
        if weights is None:
            w = len(x)
        else:
            weights = xp.asarray(weights, dtype=xp.float64)
            w = float(weights.sum())
        mx, my = (
            xp.average(x, axis=0, weights=weights),
            xp.average(y, axis=0, weights=weights),
        )
        xc, yc = x - mx, y - my
        weighted_x = xc if weights is None else xc * weights[:, None]
        covariance = yc.T @ weighted_x
        energy = xp.einsum("ij,ij->", xc, weighted_x)
        if xp is not np:
            # ICP keeps points on the device; only sixteen float64 statistics cross the bus.
            stats = xp.concatenate(
                (mx, my, covariance.ravel(), energy.reshape(1))
            ).get()
            mx, my, covariance, energy = (
                stats[:3],
                stats[3:6],
                stats[6:15].reshape(3, 3),
                stats[15],
            )
        dx, dy = mx - self.source, my - self.target
        fraction = w / (self.weight + w)
        cross = self.weight * fraction
        self.cov += covariance + cross * np.outer(dy, dx)
        self.energy += energy + cross * (dx @ dx)
        self.source += fraction * dx
        self.target += fraction * dy
        self.weight += w
        self.count += len(x)

    def fit(self, *, scale):
        u, sv, vt = np.linalg.svd(self.cov)
        if self.count < 3 or sv[1] <= 3 * np.finfo(float).eps * sv[0]:
            raise ValueError("Point correspondences do not determine a unique rotation")
        sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        if sign[-1] < 0 and np.isclose(sv[1], sv[2], rtol=1e-12, atol=0):
            raise ValueError(
                "Point correspondences do not determine a unique proper rotation"
            )
        matrix = np.eye(4)
        matrix[:3, :3] = (u * sign) @ vt
        if scale:
            matrix[:3, :3] *= (sv @ sign) / self.energy
        matrix[:3, 3] = self.target - matrix[:3, :3] @ self.source
        return matrix


class CPUIndex:
    xp = np

    def __init__(self, points, workers):
        self.tree = cKDTree(points)
        self.workers = workers

    def query(self, xyz):
        return self.tree.query(xyz, workers=self.workers)[0]

    def correspondences(self, xyz, radius):
        ds, idx = self.tree.query(
            xyz, workers=self.workers, distance_upper_bound=radius
        )
        keep = np.isfinite(ds)
        return xyz[keep], self.tree.data[idx[keep]]


def point_index(points, backend, workers):
    if backend == "cuda":
        from .cuda import Nearest

        return Nearest(points)
    return CPUIndex(points, workers)


def rigid_icp(source, target, backend, workers):
    matrix = np.eye(4)
    index = point_index(target, backend, workers)
    xp = index.xp
    source = xp.asarray(source)
    steps = []
    motion = None
    status = "iteration_limit"
    for _ in range(ICP_ITERATIONS):
        pairs = PointPairs()
        current = xp.asarray(matrix)
        for start in range(0, len(source), BATCH):
            x = transform(source[start : start + BATCH], current)
            first, second = index.correspondences(x, ICP_RADIUS)
            pairs.add(first, second, xp=xp)
        try:
            update = pairs.fit(scale=False)
        except ValueError:
            status = "insufficient_overlap"
            break
        matrix = update @ matrix
        steps.append(pairs.count)
        motion = np.linalg.norm(pairs.target - pairs.source)
        motion += np.linalg.norm(update[:3, :3] - np.eye(3)) * np.sqrt(
            pairs.energy / pairs.weight
        )
        if motion < ICP_MOTION_TOL:
            status = "converged"
            break
    return matrix, {
        "status": status,
        "iterations": len(steps),
        "pairs_per_update": steps,
        "last_motion_bound_m": motion,
    }

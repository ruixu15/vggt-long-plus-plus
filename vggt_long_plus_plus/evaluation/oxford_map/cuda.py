"""Optional CuPy backend. The core and the CPU implementation never import CUDA."""

from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np


@lru_cache(maxsize=1)
def module():
    return cp.RawModule(
        code=Path(__file__).with_name("kernels.cu").read_text(),
        options=("--std=c++11", "--fmad=false"),
    )


def launch(name, count, args):
    module().get_function(name)(((count + 255) // 256,), (256,), args)


class Nearest:
    """Exact point distances. Morton order only groups nearby bounding boxes."""

    xp = cp

    def __init__(self, target):
        n = len(target)
        if not 0 < n < 2**31:
            raise ValueError(
                "CUDA nearest-neighbour indices require fewer than 2^31 points"
            )
        xyz = cp.ascontiguousarray(cp.asarray(target, dtype=cp.float32))
        low = xyz.min(axis=0).astype(cp.float64)
        span = xyz.max(axis=0).astype(cp.float64) - low
        scale = (2**21 - 1) / cp.where(span > 0, span, 1)
        codes = cp.empty(n, dtype=cp.uint64)
        self.n = np.int32(n)
        launch("morton", n, (xyz, low, scale, codes, self.n))
        self.points = xyz[cp.argsort(codes)]
        del codes, xyz
        cap = 1 << (((n + 15) // 16) - 1).bit_length()
        self.cap = np.int32(cap)
        self.boxes = cp.empty((2 * cap, 6), dtype=cp.float32)
        launch("leaves", cap, (self.points, self.n, self.cap, self.boxes))
        first = cap // 2
        while first:
            launch("parents", first, (self.boxes, np.int32(first)))
            first //= 2

    def _nearest(self, xyz, radius):
        queries = cp.ascontiguousarray(cp.asarray(xyz, dtype=cp.float64))
        distances = cp.empty(len(xyz), dtype=cp.float64)
        indices = cp.empty(len(xyz), dtype=cp.int32)
        launch(
            "nearest",
            len(xyz),
            (
                self.points,
                self.n,
                self.cap,
                self.boxes,
                queries,
                np.int32(len(xyz)),
                np.float64(radius**2),
                distances,
                indices,
            ),
        )
        return distances, indices

    def query(self, xyz):
        distances, _ = self._nearest(xyz, np.inf)
        return distances.get()

    def correspondences(self, xyz, radius):
        _, indices = self._nearest(xyz, radius)
        keep = indices >= 0
        return xyz[keep], self.points[indices[keep]]


class Projector:
    def __init__(self, xyz, ids, intrinsics, shape):
        self.xyz, self.ids = cp.asarray(xyz), cp.asarray(ids)
        self.k = cp.asarray(intrinsics, dtype=cp.float64)
        self.h, self.w = shape
        self.output = cp.empty(shape, dtype=cp.uint64)

    def __call__(self, starts, counts, matrix, far):
        self.output.fill(np.iinfo(np.uint64).max)
        if len(starts):
            module().get_function("project")(
                (len(starts),),
                (256,),
                (
                    self.xyz,
                    self.ids,
                    cp.asarray(starts),
                    cp.asarray(counts),
                    cp.asarray(matrix),
                    self.k,
                    np.int32(self.w),
                    np.int32(self.h),
                    np.float64(far),
                    self.output,
                ),
            )
        return self.output.get()

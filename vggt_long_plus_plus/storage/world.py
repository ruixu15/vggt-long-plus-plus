"""Final per-frame pointmaps from their local cameras and chunk alignment."""

from itertools import groupby
from pathlib import Path

import numpy as np

from .predictions import PredictionStore


def _neighbors(xy, w):
    x, y = xy.T
    i, j = xy.astype(np.intp).T
    u, v = x - i, y - j
    right, lower = np.ceil(xy).astype(np.intp).T
    pixels = np.stack((j * w + i, j * w + right, lower * w + i, lower * w + right), 1)
    weights = np.stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v), 1)
    return pixels.ravel(), weights


class WorldPointmaps:
    def __init__(self, run, *, frame_ids=None):
        run = Path(run)
        self.store = PredictionStore(run / "local")
        with np.load(run / "map_cameras.npz") as data:
            self.sequence = str(data["sequence"].item())
            ids = data["frame_ids"]
            selected = slice(None) if frame_ids is None else np.isin(ids, frame_ids)
            self.ids = ids[selected]
            self.poses = data["poses"][selected]
            self.owners = data["owners"][selected]
            self.transforms = data["chunk_to_world"]

    def _windows(self):
        for chunk, pairs in groupby(
            zip(self.owners, self.ids), key=lambda pair: pair[0]
        ):
            frames = [int(frame) for _, frame in pairs]
            yield chunk, frames, self.transforms[chunk]

    def __iter__(self):
        for chunk, frames, transform in self._windows():
            for f, view in self.store.load_geometry(chunk, frames).items():
                yield f, view.world_points(transform=transform)

    def _sparse(self, chunk, transform, pixels):
        active = [f for f, indices in pixels.items() if indices.size]
        maps = self.store.load_geometry(chunk, active)
        for f, indices in pixels.items():
            if indices.size:
                yield f, maps[f].world_points(indices, transform=transform)
            else:
                yield f, np.empty((0, 3))

    def dynamic(self):
        """Yield frame IDs and colored foreground points in the final world frame."""
        for chunk, frames, transform in self._windows():
            ids, masks, rgb = self.store.load_motion(chunk, "frames", "dynamic", "rgb")
            offsets = np.r_[0, np.cumsum(np.count_nonzero(masks, axis=(1, 2)))]
            slots = dict(zip(frames, np.searchsorted(ids, frames), strict=True))
            pixels = {f: np.flatnonzero(masks[i]) for f, i in slots.items()}
            for f, points in self._sparse(chunk, transform, pixels):
                i = slots[f]
                colors = rgb[offsets[i] : offsets[i + 1]]
                valid = np.isfinite(points).all(1)
                yield f, points[valid], colors[valid]

    def tracks(self):
        """Yield frame IDs, track IDs, image coordinates and world positions."""
        for chunk, frames, transform in self._windows():
            times, ids, xy, scores = self.store.load_motion(
                chunk, "frames", "ids", "xy", "scores"
            )
            h, w = self.store.load_window_metadata(chunk)["image_size"]
            pixels, observations = {}, {}
            for f, i in zip(frames, np.searchsorted(times, frames), strict=True):
                visibility, confidence = scores[i].T
                x, y = xy[i].T
                keep = (visibility >= 128) & (confidence >= 128)
                keep &= (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
                uv = xy[i, keep]
                pixels[f], weights = _neighbors(uv, w)
                observations[f] = ids[keep], uv, weights
            for f, points in self._sparse(chunk, transform, pixels):
                keys, uv, weights = observations[f]
                xyz = np.einsum("ni,nij->nj", weights, points.reshape(-1, 4, 3))
                valid = np.isfinite(xyz).all(1)
                yield f, keys[valid], uv[valid], xyz[valid]

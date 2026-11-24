"""Final per-frame pointmaps from their local cameras and chunk alignment."""

from itertools import groupby
from pathlib import Path

import numpy as np

from .predictions import PredictionStore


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

    def __iter__(self):
        for chunk, pairs in groupby(
            zip(self.owners, self.ids), key=lambda pair: pair[0]
        ):
            frames = [int(frame) for _, frame in pairs]
            transform = self.transforms[chunk]
            samples = self.store.sample_point_map(
                chunk,
                frames,
                confidence_threshold_ratio=0,
                sample_ratio=1,
                filter_confidence=False,
            )
            for frame, sample in samples.items():
                grid = np.full((*sample.image_size, 3), np.nan, dtype=np.float64)
                grid.reshape(-1, 3)[sample.flat_indices] = (
                    sample.points @ transform[:3, :3].T + transform[:3, 3]
                )
                yield frame, grid

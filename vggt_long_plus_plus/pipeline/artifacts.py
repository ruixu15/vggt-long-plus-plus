import numpy as np
from PIL import Image

from vggt_long_plus_plus.storage.point_cloud import write_ply


class RunArtifacts:
    def __init__(self, config, frames, store, output, rng):
        self.config, self.frames, self.store = config, frames, store
        self.output, self.rng = output, rng
        self.streaming_map = None

    def write_dense_map(self):
        with self.streaming_map.snapshot() as snapshot:
            return write_ply(
                self.output / "final_map.ply",
                ((xyz, rgb) for _, _, xyz, rgb in snapshot.chunks()),
            )

    def _sample_colors(self, frame_id, sample):
        if not len(sample.flat_indices):
            return np.empty((0, 3), dtype=np.uint8)
        pixels = self.frames.resize(
            frame_id, sample.image_size[::-1], Image.Resampling.BILINEAR
        )
        return pixels.reshape(-1, 3)[sample.flat_indices]

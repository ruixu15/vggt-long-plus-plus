from io import BytesIO

import numpy as np
from PIL import Image

from vggt_long_plus_plus.storage.point_cloud import write_ply


class RunArtifacts:
    def __init__(self, config, dataset, store, output, rng):
        self.config, self.dataset, self.store = config, dataset, store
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
        # Read each compressed image once instead of interleaving Pillow's
        # incremental file reads across the image workers.
        with open(self.dataset.frame_path(frame_id), "rb") as handle:
            encoded = handle.read()
        with Image.open(BytesIO(encoded)) as source:
            image = source.convert("RGB").resize(
                (sample.image_size[1], sample.image_size[0]),
                Image.Resampling.BILINEAR,
            )
        return np.asarray(image).reshape(-1, 3)[sample.flat_indices]

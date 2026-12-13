"""Pi4 dense inference across full and partial batches."""

import unittest
from types import SimpleNamespace

import torch

from vggt_long_plus_plus.reconstruction.pi4_adapter import Pi4Adapter


class Pi4InferenceTest(unittest.TestCase):
    def test_dense_batches_keep_frame_order_and_pixel_grid(self):
        sizes = []

        def point_head(tokens, height, width):
            sizes.append(len(tokens))
            z = tokens[:, None, None].expand(-1, height, width)
            rays = torch.stack((z, -z), dim=-1)
            return rays, z, z - 1, None

        def refine(rays, log_z, features):
            return torch.cat((rays, log_z.unsqueeze(-1)), dim=-1)

        adapter = Pi4Adapter.__new__(Pi4Adapter)
        adapter.model = SimpleNamespace(point_head=point_head, depth_refiner=refine)
        tokens = torch.arange(5, dtype=torch.float32)
        points, confidence = adapter._dense(tokens, 256, 512)

        self.assertEqual(sizes, [4, 1])
        self.assertEqual(points.shape, (1, 5, 256, 512, 3))
        self.assertEqual(confidence.shape, (1, 5, 256, 512))
        torch.testing.assert_close(points[0, :, -1, -1, 2], tokens)
        torch.testing.assert_close(confidence[0, :, 0, -1], (tokens - 1).sigmoid())

    def test_pi4_requires_frozen_weights(self):
        with self.assertRaisesRegex(ValueError, "online_adaptation.enabled"):
            Pi4Adapter({"online_adaptation": {"enabled": True}}, None)

    def test_window_sizes(self):
        from vggt_long_plus_plus.config import CONFIG_DIR, load_config

        for preset in (None, CONFIG_DIR / "models/pi4.yaml"):
            config = load_config("kitti", preset)
            local, keyframe = config["local_chunk"], config["keyframe_chunk"]
            self.assertEqual(
                (
                    local["chunk_size"],
                    local["chunk_overlap"],
                    keyframe["chunk_size"],
                    keyframe["chunk_overlap"],
                ),
                (20, 3, 75, 25),
            )

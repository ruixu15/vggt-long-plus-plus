"""Pi4 dense prediction and camera gradients."""

import unittest
from types import SimpleNamespace

import torch

from vggt_long_plus_plus.config import CONFIG_DIR, load_config
from vggt_long_plus_plus.reconstruction.pi4_adapter import Pi4Adapter


class Pi4InferenceTest(unittest.TestCase):
    def setUp(self):
        self.batches = []

        def point_head(tokens, height, width):
            self.batches.append(tokens.tolist())
            y, x = torch.meshgrid(
                torch.arange(height), torch.arange(width), indexing="ij"
            )
            rays = torch.stack((x, y), dim=-1) / tokens[:, None, None, None]
            log_z = tokens.log()[:, None, None, None].expand(-1, height, width, 1)
            return rays, log_z, log_z[..., 0], None

        def refine(rays, log_z, features):
            z = log_z.exp()
            return torch.cat((rays * z, z), dim=-1)

        self.adapter = Pi4Adapter.__new__(Pi4Adapter)
        self.adapter.model = SimpleNamespace(
            point_head=point_head, depth_refiner=refine
        )

    def test_dense_batches_keep_frame_order_and_pixel_grid(self):
        tokens = torch.arange(2.0, 7.0)
        k, points, confidence = self.adapter._dense(tokens, 256, 512)
        self.assertEqual(self.batches, [[2.0, 3.0, 4.0, 5.0], [6.0]])
        self.assertEqual(points.shape, (1, 5, 256, 512, 3))
        self.assertEqual(confidence.shape, (1, 5, 256, 512))
        torch.testing.assert_close(k[0, :, 0, 0], tokens)
        torch.testing.assert_close(points[0, :, -1, -1, 2], tokens)
        torch.testing.assert_close(confidence[0, :, 0, -1], tokens.log().sigmoid())

    def test_camera_gradients_follow_selected_frames(self):
        tokens = torch.arange(2.0, 7.0, requires_grad=True)
        k, points, confidence = self.adapter._dense(tokens, 6, 8, [3, 1])
        self.assertCountEqual(
            [f for batch in self.batches for f in batch], tokens.tolist()
        )
        torch.testing.assert_close(k[0, :, 0, 0], tokens)
        torch.testing.assert_close(points[0, :, 0, 0, 2], tokens)
        self.assertFalse(points.requires_grad or confidence.requires_grad)
        k[..., 0, 0].sum().backward()
        torch.testing.assert_close(tokens.grad, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]))

    def test_adaptation_defaults(self):
        pi3 = load_config("kitti")["online_adaptation"]
        pi4 = load_config("kitti", CONFIG_DIR / "models/pi4.yaml")["online_adaptation"]
        self.assertTrue(pi3["enabled"] and pi4["enabled"])
        self.assertFalse(pi3["activation_checkpoint"])
        self.assertTrue(pi4["activation_checkpoint"])
        self.assertEqual(
            pi4["optimizer"],
            dict(
                learning_rate=0.1, weight_decay=0.5, beta1=0.5, beta2=0.999, eps=0.001
            ),
        )

    def test_window_sizes(self):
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

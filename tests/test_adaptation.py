"""Camera consistency and sequence weight snapshots."""

import unittest
from threading import Lock
from types import SimpleNamespace

import torch
from torch import nn

from vggt_long_plus_plus.config import CONFIG_DIR, load_config
from vggt_long_plus_plus.reconstruction.consistency import (
    CameraPrediction,
    consistency_loss,
    metric_translation,
    ray_features,
    ray_huber,
)
from vggt_long_plus_plus.reconstruction.epipolar import image_epipolar_loss
from vggt_long_plus_plus.reconstruction.lora import LoRALinear
from vggt_long_plus_plus.reconstruction.online_adaptation import CameraGuidedAdaptation
from vggt_long_plus_plus.reconstruction.pi4_adapter import Pi4Adapter


class CameraLossTest(unittest.TestCase):
    def test_ray_huber_matches_full_pixel_grid(self):
        y, x = torch.meshgrid(torch.arange(6), torch.arange(8), indexing="ij")
        pixel = torch.stack((x, y), dim=-1)
        k = torch.tensor([[10.0, 0.0, 3.5], [0.0, 12.0, 2.5], [0.0, 0.0, 1.0]])
        cameras = k.repeat(3, 1, 1)
        cameras[1, 0, 2] += 0.25
        cameras[2, 1, 1] = 4
        cameras.requires_grad_()

        def rays(camera):
            focal = camera[..., :2, :2].diagonal(dim1=-2, dim2=-1)
            return (pixel - camera[..., None, None, :2, 2]) / focal[..., None, None, :]

        diff = rays(cameras) - rays(k)
        rms = torch.linalg.vector_norm(diff.flatten(1), dim=-1) / (6 * 8) ** 0.5
        expected = 2 * nn.functional.huber_loss(
            rms, torch.zeros_like(rms), delta=0.1, reduction="none"
        )
        actual = ray_huber(ray_features(cameras, 6, 8) - ray_features(k, 6, 8), 0.1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), cameras)[0],
            torch.autograd.grad(expected.sum(), cameras)[0],
        )

    def test_parallax_weights_are_symmetric_and_detached(self):
        a = torch.tensor([[[0.03, 0.04, 0.0]]], requires_grad=True)
        b = torch.tensor([[[0.08, -0.06, 0.0]]], requires_grad=True)
        da, db = torch.tensor([[5.0]]), torch.tensor([[10.0]])

        def loss(x, y, dx, dy):
            return metric_translation(x, y, dx, dy, 0.01, 1e-6)

        value = loss(a, b, da, db)
        torch.testing.assert_close(value, loss(b, a, db, da))
        torch.testing.assert_close(value, loss(8 * a, 8 * b, 8 * da, 8 * db))
        self.assertEqual(loss(0 * a, b, da, db).item(), 0.0)
        self.assertEqual(loss(a, 0 * b, da, db).item(), 0.0)
        expected = 0.25 * (a - b).square().sum() / (a.square() + b.square()).sum()
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(
            torch.autograd.grad(value, (a, b)), torch.autograd.grad(expected, (a, b))
        )

    def test_both_windows_receive_pose_and_calibration_gradients(self):
        def predict(order, scale):
            poses = torch.eye(4).repeat(1, 3, 1, 1)
            poses[0, :, 0, 3] = torch.tensor(order) * scale
            k = torch.diag(torch.tensor([scale, scale, 1.0])).repeat(1, 3, 1, 1)
            return CameraPrediction(
                {frame: i for i, frame in enumerate(order)},
                (8, 8),
                poses.requires_grad_(),
                k.requires_grad_(),
                torch.ones(1, 3),
                torch.ones(1, 3, 8, 8),
            )

        a, b = predict([2, 1, 0], 4.0), predict([1, 0, 2], 5.0)
        config = load_config()["online_adaptation"]["loss"]
        pixels = torch.tensor([[1.0, 2.0], [3.0, 5.0]])
        matches = [(0, 2, pixels, pixels + 1)]
        camera = consistency_loss(a, b, [0, 1, 2], config, metric=True)
        sampson = image_epipolar_loss((a, b), matches, confidence_threshold_ratio=0.75)
        for term in (camera, sampson):
            gradients = torch.autograd.grad(
                term, (a.camera_poses, b.camera_poses, a.intrinsics, b.intrinsics)
            )
            for gradient in gradients:
                self.assertGreater(gradient.norm().item(), 0.0)


class SequenceWeightsTest(unittest.TestCase):
    def test_pi4_shares_one_offset_across_registers(self):
        decoder = nn.Module()
        tokens = torch.arange(20.0).view(1, 1, 5, 4)
        decoder.register_tokens = nn.Parameter(tokens, requires_grad=False)
        decoder.frame_block, decoder.global_block, decoder.readout = (
            nn.Identity(),
            nn.Identity(),
            nn.Identity(),
        )
        adapter = Pi4Adapter.__new__(Pi4Adapter)
        adapter.device = torch.device("cpu")
        adapter.model = SimpleNamespace(
            geometry_decoder=decoder, point_head=SimpleNamespace(points=nn.Identity())
        )
        config = load_config("kitti", CONFIG_DIR / "models/pi4.yaml")
        adaptation = CameraGuidedAdaptation(adapter, config, image_features=None)
        (delta,) = adaptation.optimizer.param_groups[0]["params"]
        self.assertEqual(delta.shape, (4,))
        decoder.readout(decoder.register_tokens).sum().backward()
        torch.testing.assert_close(delta.grad, torch.full_like(delta, 5.0))
        with torch.no_grad():
            delta.fill_(1.0)
            snapshot = adaptation.snapshot()
            delta.fill_(2.0)
        adapter.forward_prepared = lambda _: decoder.register_tokens
        lock = Lock()
        torch.testing.assert_close(
            adapter.infer_context(None, lock, snapshot), tokens + 1
        )
        torch.testing.assert_close(adapter.infer_context(None, lock, None), tokens)
        torch.testing.assert_close(decoder.register_tokens, tokens + 2)

    def test_pi3_snapshot_preserves_both_factors(self):
        base = nn.Linear(3, 2).requires_grad_(False)
        layer = LoRALinear(base, dict(rank=1, alpha=1), torch.Generator())
        x = torch.ones(3)
        with torch.no_grad():
            layer.lora_a.fill_(1.0)
            layer.lora_b.fill_(1.0)
            snapshot = layer.snapshot()
            layer.lora_a.fill_(2.0)
            layer.lora_b.fill_(2.0)
        with layer.use_snapshot(snapshot):
            torch.testing.assert_close(layer(x), base(x) + 3)
        with layer.use_snapshot(()):
            torch.testing.assert_close(layer(x), base(x))
        torch.testing.assert_close(layer(x), base(x) + 12)

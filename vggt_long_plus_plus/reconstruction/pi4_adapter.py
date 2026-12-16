from __future__ import annotations

import torch
from torch.nn.utils.parametrize import register_parametrization

from .chunk_adapter import ChunkAdapter, NetworkOutput, intrinsics_from_points
from .corrections import SequenceCorrection, checkpoint_block
from .inference import (
    cast_frozen_linears,
    finish_inference_timer,
    start_inference_timer,
)
from .motion import MotionStream
from .pi4_tracking import track


class RegisterCorrection(SequenceCorrection):
    def __init__(self, tokens):
        super().__init__()
        self.delta = torch.nn.Parameter(tokens.new_zeros(tokens.shape[-1]))

    def forward(self, tokens):
        weights = self.weights
        return tokens + weights[0] if weights else tokens


def _enable_deterministic_padding(points):
    # Explicit border copies make the padding gradient deterministic on CUDA.
    def border(_module, inputs):
        (x,) = inputs
        x = torch.cat((x[..., :1], x, x[..., -1:]), dim=-1)
        return (torch.cat((x[..., :1, :], x, x[..., -1:, :]), dim=-2),)

    for conv in points.modules():
        if isinstance(conv, torch.nn.Conv2d) and conv.padding_mode == "replicate":
            assert conv.padding == (1, 1)
            conv.padding_mode = "zeros"
            conv.padding = (0, 0)
            conv.register_forward_pre_hook(border)


class Pi4Adapter(ChunkAdapter):
    """Pi4 with a shared geometry register offset."""

    patch_size = 16
    metric = True

    def __init__(self, config: dict, frames) -> None:
        from pi4 import Pi4

        super().__init__(config, frames)
        if self.device.type != "cuda":
            raise ValueError(
                "Pi4 inference requires CUDA for sparse geometry refinement"
            )
        model = Pi4.from_pretrained(config["model"]["weights"])
        autocast_blocks = [model.encoder, model.geometry_decoder]
        if config["model"].get("motion"):
            self.motion = MotionStream()
            autocast_blocks.extend(
                (model.motion_decoder, model.motion_mask, model.tracker)
            )
        else:
            self.motion = None
            del model.motion_decoder, model.tracker, model.motion_mask
        model.requires_grad_(False)
        cast_frozen_linears(autocast_blocks, torch.bfloat16)
        self.model = model.to(self.device)
        self.image_mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(
            3, 1, 1
        )
        self.image_std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(
            3, 1, 1
        )

    def install_adaptation(self, config):
        decoder = self.model.geometry_decoder
        if config["online_adaptation"]["activation_checkpoint"]:
            decoder.frame_block = checkpoint_block(decoder.frame_block)
            decoder.global_block = checkpoint_block(decoder.global_block)
            decoder.readout = checkpoint_block(decoder.readout)
        correction = RegisterCorrection(decoder.register_tokens)
        register_parametrization(decoder, "register_tokens", correction)
        _enable_deterministic_padding(self.model.point_head.points)
        return (correction,)

    def _encode_images(self, images):
        return self.model.encoder((images - self.image_mean) / self.image_std)

    def _point_batch(self, tokens, height, width):
        rays, log_z, logits, features = self.model.point_head(tokens, height, width)
        with torch.no_grad():
            coarse = log_z.exp().clamp_min(1e-6).log()
            points = self.model.depth_refiner(rays, coarse, features)
            confidence = logits.sigmoid()
        if rays.requires_grad:
            # Recover intrinsics through the rays at fixed refined depth.
            z = points[..., 2:]
            points = torch.cat((rays * z, z), dim=-1)
        return points, confidence

    def _dense(self, tokens, height, width, gradient_indices=None):
        """Batch by pixel count and retain gradients only for observed frames."""
        batch_size = max(1, 512 * 1024 // (height * width))
        if gradient_indices is None:
            batches = (
                self._point_batch(batch, height, width)
                for batch in tokens.split(batch_size)
            )
            points, confidence = (
                torch.cat(field).unsqueeze(0) for field in zip(*batches, strict=True)
            )
            return intrinsics_from_points(points), points, confidence

        selected = set(gradient_indices)
        frames = [None] * len(tokens)
        for grad in (False, True):
            indices = [i for i in range(len(tokens)) if (i in selected) == grad]
            for start in range(0, len(indices), batch_size):
                take = indices[start : start + batch_size]
                with torch.set_grad_enabled(grad):
                    points, confidence = self._point_batch(tokens[take], height, width)
                    intrinsics = intrinsics_from_points(points)
                for i, k, point, conf in zip(
                    take, intrinsics, points.detach(), confidence, strict=True
                ):
                    frames[i] = k, point, conf
        return tuple(
            torch.stack(field).unsqueeze(0) for field in zip(*frames, strict=True)
        )

    @torch.no_grad()
    def _predict_motion(self, prepared, images, initial, geometry, positions):
        model = self.model
        frames = prepared.owned_ids
        start = frames[0] - prepared.frame_ids[0]
        # The next owner starts at the shared frame just past this interval.
        order = prepared.inverse[start : start + len(frames) + 1]
        rows = torch.tensor(order, device=images.device)
        rgb = images[rows]
        tokens = model.motion_decoder(initial, geometry, positions, 1, len(images))[
            :, 5:
        ]
        normalized = (rgb[: len(frames)] - self.image_mean) / self.image_std
        mask = model.motion_mask(tokens[rows[: len(frames)]], normalized).sigmoid()

        def predict(seeds):
            return track(model.tracker, tokens, images, order[0], seeds)[rows]

        return self.motion.advance(frames, rgb, mask, predict)

    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        from pi4.models.layers import patch_positions

        started = start_inference_timer(self.device)
        frames, _, height, width = images.shape
        positions = patch_positions(
            frames, height // self.patch_size, width // self.patch_size, self.device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = prepared.encode(images, self._encode_images)
            geometry, initial = self.model.geometry_decoder(
                tokens, positions, 1, frames
            )
            motion = None
            if self.motion is not None and prepared.owned_ids:
                motion = self._predict_motion(
                    prepared, images, initial, geometry, positions
                )
        del tokens, initial
        poses = self.model.camera_head(geometry, positions).reshape(1, frames, 4, 4)
        patches = geometry[:, 5:]
        scale = self.model.metric_head(patches, positions[:, 5:], 1)[0]
        intrinsics, points, confidence = self._dense(
            patches, height, width, gradient_indices
        )
        poses[..., :3, 3].mul_(scale)
        prediction = dict(
            motion=motion,
            camera_poses=poses,
            intrinsics=intrinsics,
            local_points=points.mul_(scale.detach()),
            point_confidence=confidence,
        )
        return NetworkOutput(prediction, finish_inference_timer(self.device, started))

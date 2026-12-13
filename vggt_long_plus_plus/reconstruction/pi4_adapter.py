from __future__ import annotations

import torch

from .chunk_adapter import ChunkAdapter, NetworkOutput, intrinsics_from_points
from .inference import finish_inference_timer, start_inference_timer


class Pi4Adapter(ChunkAdapter):
    """Frozen Pi4 geometry for local, keyframe and loop chunks."""

    patch_size = 16

    def __init__(self, config: dict, frames) -> None:
        if config.get("online_adaptation", {}).get("enabled", False):
            raise ValueError("Pi4 requires online_adaptation.enabled: false")
        from pi4 import Pi4

        super().__init__(config, frames)
        if self.device.type != "cuda":
            raise ValueError(
                "Pi4 inference requires CUDA for sparse geometry refinement"
            )
        model = Pi4.from_pretrained(config["model"]["weights"])
        del model.motion_decoder, model.tracker, model.motion_mask
        model.requires_grad_(False)
        # These projections always run under BF16 autocast.
        for block in (model.encoder, model.geometry_decoder):
            for module in block.modules():
                if isinstance(module, torch.nn.Linear):
                    module.to(dtype=torch.bfloat16)
        self.model = model.to(self.device)
        self.image_mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(
            3, 1, 1
        )
        self.image_std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(
            3, 1, 1
        )

    def _encode_images(self, images):
        return self.model.encoder((images - self.image_mean) / self.image_std)

    def _dense(self, tokens, height, width):
        """Batch independent point predictions and refinement within a pixel budget."""
        batch_size = max(1, 512 * 1024 // (height * width))
        points, confidence = [], []
        for batch in tokens.split(batch_size):
            rays, log_z, logits, features = self.model.point_head(batch, height, width)
            coarse = log_z.exp().clamp_min(1e-6).log()
            points.append(self.model.depth_refiner(rays, coarse, features))
            confidence.append(logits.sigmoid())
        return torch.cat(points).unsqueeze(0), torch.cat(confidence).unsqueeze(0)

    @torch.inference_mode()
    def _run_network(self, prepared, images) -> NetworkOutput:
        from pi4.models.layers import patch_positions

        started = start_inference_timer(self.device)
        frames, _, height, width = images.shape
        positions = patch_positions(
            frames, height // self.patch_size, width // self.patch_size, self.device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = prepared.encode(images, self._encode_images)
            geometry = self.model.geometry_decoder(tokens, positions, 1, frames)[0]
        del tokens
        poses = self.model.camera_head(geometry, positions).reshape(1, frames, 4, 4)
        patches = geometry[:, 5:]
        scale = self.model.metric_head(patches, positions[:, 5:], 1)[0]
        points, confidence = self._dense(patches, height, width)
        intrinsics = intrinsics_from_points(points)
        poses[..., :3, 3].mul_(scale)
        prediction = dict(
            camera_poses=poses,
            intrinsics=intrinsics,
            local_points=points.mul_(scale),
            point_confidence=confidence,
        )
        return NetworkOutput(prediction, finish_inference_timer(self.device, started))

from __future__ import annotations

import torch

from vggt_long_plus_plus.adaptation.lora import install_lora

from .base import ChunkAdapter, cast_frozen_linears, imagenet_stats
from .outputs import NetworkOutput


class DA3Adapter(ChunkAdapter):
    """DA3 Nested with sequence LoRA on cross-view attention."""

    patch_size = 14
    metric = True

    def _load_model(self, config):
        from vggt_long_plus_plus.models.da3 import load_model

        self.image_mean, self.image_std = imagenet_stats(self.device)
        model = load_model(config["model"]["weights"])
        cast_frozen_linears(
            (model.da3.backbone, model.da3_metric.backbone), torch.bfloat16
        )
        return model

    def _install_adaptation(self, config):
        encoder = self.model.da3.backbone.pretrained
        return install_lora(encoder.blocks, config, first_global=encoder.alt_start)

    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        from depth_anything_3.utils.geometry import affine_inverse, as_homogeneous

        images = (images - self.image_mean) / self.image_std
        # Isolate depth quantile sampling from window scheduling.
        with (
            torch.random.fork_rng(devices=[self.device]),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            output = self.model(images.unsqueeze(0))
        return NetworkOutput(
            camera_poses=affine_inverse(as_homogeneous(output.extrinsics)),
            intrinsics=output.intrinsics,
            depth=output.depth.detach(),
            confidence=output.depth_conf - 1.0,
        )

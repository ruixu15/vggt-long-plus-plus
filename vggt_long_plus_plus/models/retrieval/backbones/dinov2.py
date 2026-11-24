"""Local DINOv2 ViT-B/14 features and scene tokens for SALAD inference."""

import torch
import torch.nn as nn


class DINOv2(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        from vggt_long_plus_plus.models.retrieval.dino.models.vision_transformer import (
            vit_base,
        )

        self.model = vit_base(
            img_size=518,
            patch_size=14,
            init_values=1.0,
            ffn_layer="mlp",
            block_chunks=0,
            num_register_tokens=0,
            interpolate_antialias=False,
            interpolate_offset=0.1,
        )
        if weights is not None:
            self.model.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )

    def forward(self, images):
        batch, _, height, width = images.shape
        tokens = self.model.prepare_tokens_with_masks(images)
        for block in self.model.blocks:
            tokens = block(tokens)
        tokens = self.model.norm(tokens)
        features = tokens[:, 1:].reshape(batch, height // 14, width // 14, 768)
        return features.permute(0, 3, 1, 2), tokens[:, 0]

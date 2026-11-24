# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in licenses/encoder.Apache-2.0.txt at the repository root.

from ..models.vision_transformer import vit_large


def dinov2_vitl14_reg():
    """ViT-L/14 with four register tokens, loaded through the Pi3 checkpoint."""
    return vit_large(
        img_size=518,
        patch_size=14,
        init_values=1.0,
        ffn_layer="mlp",
        block_chunks=0,
        num_register_tokens=4,
        interpolate_antialias=True,
        interpolate_offset=0.0,
    )

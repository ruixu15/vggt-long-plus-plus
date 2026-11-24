"""DINOv2/SALAD inference with upstream backbone and aggregator checkpoint keys."""

import torch.nn as nn

from vggt_long_plus_plus.models.retrieval.aggregators.salad import SALAD
from vggt_long_plus_plus.models.retrieval.backbones.dinov2 import DINOv2


class VPRModel(nn.Module):
    def __init__(self, dinov2_weights=None):
        super().__init__()
        self.backbone = DINOv2(dinov2_weights)
        self.aggregator = SALAD(
            num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256
        )

    def forward(self, images):
        return self.aggregator(self.backbone(images))

"""One sequence correction per selected attention projection."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional

from .corrections import SequenceCorrection, checkpoint_block


class LoRALinear(SequenceCorrection):
    snapshot_device = "cpu"

    def __init__(self, base: nn.Linear, config: dict, generator):
        super().__init__()
        self.base = base
        rank = int(config["rank"])
        self.scaling = float(config["alpha"]) / rank
        self.lora_a = nn.Parameter(
            torch.empty(
                rank, base.in_features, dtype=torch.float32, device=generator.device
            )
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                base.out_features, rank, dtype=torch.float32, device=generator.device
            )
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5), generator=generator)

    def forward(self, value):
        result = self.base(value)
        if weights := self.weights:
            a, b = weights
            low_rank = functional.linear(value, a)
            result = result + self.scaling * functional.linear(low_rank, b)
        return result


def install_pi3_lora(
    model,
    config: dict,
    *,
    seed: int,
    checkpoint_decoder: bool = False,
):
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(
        seed
    )
    layers = []
    indices = sorted(2 * block - 1 for block in config["global_blocks"])
    for index in indices:
        layer = model.decoder[index]
        wrapped = LoRALinear(layer.attn.qkv, config, generator).train(model.training)
        layer.attn.qkv = wrapped
        layers.append(wrapped)
    if checkpoint_decoder and indices:
        for index in range(indices[0], len(model.decoder)):
            model.decoder[index] = checkpoint_block(model.decoder[index])
    return tuple(layers)

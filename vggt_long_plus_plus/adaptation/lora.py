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


def install_lora(blocks, config, *, first_global):
    """Insert QKV corrections at one-based global block indices."""
    settings = config["online_adaptation"]
    lora = settings["lora"]
    device = next(blocks.parameters()).device
    generator = torch.Generator(device=device).manual_seed(
        int(config["system"]["seed"])
    )
    indices = sorted(first_global + 2 * (i - 1) for i in lora["global_blocks"])
    layers = []
    for index in indices:
        attention = blocks[index].attn
        layer = LoRALinear(attention.qkv, lora, generator).train(attention.training)
        attention.qkv = layer
        layers.append(layer)
    if settings["activation_checkpoint"] and indices:
        for index in range(indices[0], len(blocks)):
            blocks[index] = checkpoint_block(blocks[index])
    return tuple(layers)

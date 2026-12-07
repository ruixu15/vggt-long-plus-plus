"""One sequence correction per selected attention projection."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.nn import functional
from torch.utils.checkpoint import checkpoint


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        config: dict,
        generator,
    ):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        rank = int(config["rank"])
        self.scaling = float(config["alpha"]) / rank
        self.enabled = True
        self._inference_weights: tuple[torch.Tensor, torch.Tensor] | None = None
        self.lora_a = nn.Parameter(
            base.weight.new_empty(rank, base.in_features, device=generator.device)
        )
        self.lora_b = nn.Parameter(
            base.weight.new_zeros(base.out_features, rank, device=generator.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5), generator=generator)

    def forward(self, value):
        result = self.base(value)
        if self.enabled:
            a, b = (
                (self.lora_a, self.lora_b)
                if self._inference_weights is None
                else self._inference_weights
            )
            low_rank = functional.linear(value, a)
            result = result + self.scaling * functional.linear(low_rank, b)
        return result


@dataclass(frozen=True)
class LoRASnapshot:
    """A task's correction at trigger time; mutable factors are copied to CPU."""

    version: int
    stream_position: int
    layers: tuple[tuple[LoRALinear, torch.Tensor, torch.Tensor], ...]

    @contextmanager
    def activate(self):
        """Use snapshot views under the inference lock, preserving live parameters."""
        previous = [(layer, layer._inference_weights) for layer, _, _ in self.layers]
        try:
            for layer, a, b in self.layers:
                device = layer.lora_b.device
                layer._inference_weights = (
                    a.to(device),
                    b.to(device),
                )
            yield
        finally:
            for layer, weights in previous:
                layer._inference_weights = weights


@dataclass
class LoRAState:
    """Live sequence correction and its optimizer-update version."""

    layers: tuple[LoRALinear, ...]
    version: int = 0
    stream_position: int = -1

    @torch.no_grad()
    def snapshot(self) -> LoRASnapshot:
        """Capture both trainable factors under the inference lock."""
        return LoRASnapshot(
            self.version,
            self.stream_position,
            tuple(
                (
                    layer,
                    layer.lora_a.detach().to(device="cpu", copy=True),
                    layer.lora_b.detach().to(device="cpu", copy=True),
                )
                for layer in self.layers
            ),
        )


def _checkpoint_decoder_block(block, *args, **kwargs):
    if torch.is_grad_enabled():
        return checkpoint(block, *args, use_reentrant=False, **kwargs)
    return block(*args, **kwargs)


def install_pi3_lora(
    model,
    config: dict,
    *,
    seed: int,
    checkpoint_decoder: bool = False,
):
    model.requires_grad_(False)
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(
        seed
    )
    layers = []
    indices = sorted(2 * block - 1 for block in config["global_blocks"])
    for index in indices:
        layer = model.decoder[index]
        wrapped = LoRALinear(
            layer.attn.qkv,
            config,
            generator,
        )
        wrapped.train(model.training)
        layer.attn.qkv = wrapped
        layers.append(wrapped)
    if checkpoint_decoder and indices:
        for index in range(indices[0], len(model.decoder)):
            block = model.decoder[index]
            model.decoder[index] = checkpoint_wrapper(
                block, checkpoint_fn=_checkpoint_decoder_block
            ).train(block.training)
    return layers


@contextmanager
def inference_weight_context(
    adapter, *, use_adapted_weights: bool, snapshot: LoRASnapshot | None = None
):
    """Select live, snapshot, or base weights under the caller's inference lock."""
    if use_adapted_weights:
        if snapshot is None:
            yield
        else:
            with snapshot.activate():
                yield
        return
    layers = [
        (module, module.enabled)
        for module in adapter.model.modules()
        if isinstance(module, LoRALinear)
    ]
    try:
        for module, _ in layers:
            module.enabled = False
        yield
    finally:
        for module, enabled in layers:
            module.enabled = enabled

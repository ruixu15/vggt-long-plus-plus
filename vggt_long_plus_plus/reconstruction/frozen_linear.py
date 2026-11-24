"""Reuse autocast copies of immutable weights while retaining FP32 checkpoints."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional


class FrozenAutocastLinear(nn.Linear):
    def __init__(self, linear: nn.Linear, dtype: torch.dtype, *, masters=None):
        nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight, self.bias = linear.weight, linear.bias
        self.autocast_only = masters is not None
        # Ordinary detached tensors are needed by input-gradient backward even
        # when the same layer is also used inside inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            self.register_buffer(
                "_cast_weight", self.weight.to(dtype=dtype), persistent=False
            )
            self.register_buffer(
                "_cast_bias",
                None if self.bias is None else self.bias.to(dtype=dtype),
                persistent=False,
            )
            if masters is not None:
                # These layers execute exclusively inside autocast. Their FP32
                # masters are checkpoint data, not GPU compute state.
                self.weight = nn.Parameter(masters[0], requires_grad=False)
                if masters[1] is not None:
                    self.bias = nn.Parameter(masters[1], requires_grad=False)

    def forward(self, value):
        device = value.device.type
        if self.autocast_only or (
            torch.is_autocast_enabled(device)
            and torch.get_autocast_dtype(device) == self._cast_weight.dtype
        ):
            return functional.linear(value, self._cast_weight, self._cast_bias)
        return functional.linear(value, self.weight, self.bias)


def cache_frozen_linears(model, dtype, *, masters=None):
    """Install after freezing/loading the backbone, before attaching LoRA."""
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(
                model,
                name,
                FrozenAutocastLinear(
                    module,
                    dtype,
                    masters=None if masters is None else masters.get(id(module)),
                ),
            )
        else:
            cache_frozen_linears(module, dtype, masters=masters)

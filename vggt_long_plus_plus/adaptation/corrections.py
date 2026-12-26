"""Sequence weights shared by local, keyframe and loop inference."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.nn.utils.parametrize import register_parametrization
from torch.utils.checkpoint import checkpoint

WeightSnapshot = tuple[tuple[torch.Tensor, ...], ...]


class SequenceCorrection(nn.Module):
    """Direct parameters are optimized. Child modules hold the frozen backbone."""

    snapshot_device = None

    def __init__(self):
        super().__init__()
        self._context_weights = None

    @property
    def weights(self):
        if self._context_weights is None:
            return tuple(self.parameters(recurse=False))
        return self._context_weights

    def snapshot(self):
        return tuple(
            p.detach().to(device=self.snapshot_device, copy=True)
            for p in self.parameters(recurse=False)
        )

    @contextmanager
    def use_snapshot(self, weights):
        """Select captured weights or the frozen model under the inference lock."""
        previous = self._context_weights
        device = next(self.parameters(recurse=False)).device
        self._context_weights = tuple(w.to(device) for w in weights)
        try:
            yield
        finally:
            self._context_weights = previous


class RegisterCorrection(SequenceCorrection):
    def __init__(self, tokens):
        super().__init__()
        self.delta = nn.Parameter(tokens.new_zeros(tokens.shape[-1]))

    def forward(self, tokens):
        weights = self.weights
        return tokens + weights[0] if weights else tokens


def install_register_offset(module, name):
    """Share one channel offset across register tokens and views."""
    correction = RegisterCorrection(getattr(module, name))
    register_parametrization(module, name, correction)
    return (correction,)


def _checkpoint_block(block, *args, **kwargs):
    if torch.is_grad_enabled():
        return checkpoint(block, *args, use_reentrant=False, **kwargs)
    return block(*args, **kwargs)


def checkpoint_block(block):
    return checkpoint_wrapper(block, checkpoint_fn=_checkpoint_block).train(
        block.training
    )

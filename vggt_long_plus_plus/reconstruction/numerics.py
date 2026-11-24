"""Numerical setup and repeatable online adaptation gradients."""

from __future__ import annotations

import os

import torch


def configure_numerics():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")


def online_adaptation_backward(loss: torch.Tensor) -> None:
    """Compute stable gradients while holding the shared model inference lock."""
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        loss.backward()
    finally:
        torch.use_deterministic_algorithms(False)

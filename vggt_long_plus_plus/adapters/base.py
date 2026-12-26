from __future__ import annotations

import time
from abc import ABC, abstractmethod
from contextlib import ExitStack

import numpy as np
import torch
from PIL import Image

from vggt_long_plus_plus.adaptation.consistency import (
    CameraPrediction,
    prediction_depth,
)
from vggt_long_plus_plus.adaptation.corrections import (
    SequenceCorrection,
    WeightSnapshot,
)

from .inputs import (
    PreparedInference,
    input_order,
    patch_grid,
    resize_image_batch,
)
from .outputs import NetworkOutput, ReconstructionOutput


def imagenet_stats(device):
    return (
        torch.tensor(((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), device=device)
        .view(2, 3, 1, 1)
        .unbind()
    )


def cast_frozen_linears(blocks, dtype):
    """Store frozen projections in their autocast compute dtype."""
    for block in blocks:
        for layer in block.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.to(dtype=dtype)


def _synchronized_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


class ChunkAdapter(ABC):
    """Run local, keyframe and loop windows with one sequence model."""

    patch_size: int
    metric: bool

    def __init__(self, config, frames):
        self.frames = frames
        self.device = torch.device(config["system"]["device"])
        self.image_width = int(config["model"]["image_width"])
        self.frame_order_mode = config["model"]["frame_order_mode"].lower()
        self._frame_order_seed = int(config["system"]["seed"])
        model = self._load_model(config)
        self.model = model.eval().requires_grad_(False).to(self.device)
        self._corrections = (
            self._install_adaptation(config)
            if config["online_adaptation"]["enabled"]
            else ()
        )
        self.adaptation_parameters = tuple(
            p for layer in self._corrections for p in layer.parameters(recurse=False)
        )

    @abstractmethod
    def _load_model(self, config) -> torch.nn.Module:
        """Load the backbone and configure its inference precision."""

    @abstractmethod
    def _install_adaptation(self, config) -> tuple[SequenceCorrection, ...]:
        """Install and return the trainable sequence corrections."""

    @abstractmethod
    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        """Predict geometry in the chunk coordinate frame."""

    def prepare_input(
        self,
        frame_ids,
        anchor_frame_id,
        *,
        kind="local",
        source_ids=None,
        input_width=None,
        cache=None,
        retain_ids=(),
        owned_ids=(),
    ):
        # Loop contexts label their concatenated windows with local slot IDs.
        ids = tuple(frame_ids)
        order, inverse = input_order(
            ids, anchor_frame_id, self.frame_order_mode, self._frame_order_seed
        )
        sources = ids if source_ids is None else source_ids
        ordered = [sources[i] for i in order]
        size = patch_grid(
            *self.frames.size(ordered[0]), self.image_width, self.patch_size
        )
        pixels = self.frames.batch(ordered, size, Image.Resampling.LANCZOS)
        pixels = pixels.astype(np.float32)
        pixels /= 255.0
        images = torch.from_numpy(pixels).permute(0, 3, 1, 2)
        if input_width is not None:
            images = resize_image_batch(images, input_width, self.patch_size)
        if self.device.type == "cuda":
            images = images.pin_memory()
        return PreparedInference(
            ids,
            anchor_frame_id,
            inverse,
            images,
            cache=cache,
            retain_ids=retain_ids,
            owned_ids=owned_ids,
            kind=kind,
        )

    def snapshot(self) -> WeightSnapshot:
        return tuple(layer.snapshot() for layer in self._corrections)

    def infer_context(self, prepared, lock, snapshot):
        """Use the weights captured for the batch that triggered this window."""
        with lock, ExitStack() as stack:
            for i, layer in enumerate(self._corrections):
                weights = snapshot[i] if snapshot is not None else ()
                stack.enter_context(layer.use_snapshot(weights))
            return self.forward_prepared(prepared)

    def _predict(self, prepared, gradient_indices=None):
        images = prepared.images.to(
            self.device, non_blocking=prepared.images.is_pinned()
        )
        started = _synchronized_time(self.device)
        network = self._run_network(prepared, images, gradient_indices)
        elapsed = _synchronized_time(self.device) - started
        return network, network.to_reconstruction(prepared, elapsed)

    def forward_for_update(self, prepared, gradient_frames):
        """Keep camera gradients for the pair loss and publish detached geometry."""
        positions = prepared.positions
        indices = [positions[f] for f in sorted(gradient_frames) if f in positions]
        network, output = self._predict(prepared, indices)
        cameras = CameraPrediction(
            positions=positions,
            image_size=output.image_size,
            camera_poses=network.camera_poses,
            intrinsics=network.intrinsics,
            depth_units=prediction_depth(network.depth),
            confidence=network.confidence,
        )
        return cameras, output

    @torch.inference_mode()
    def forward_prepared(self, prepared: PreparedInference) -> ReconstructionOutput:
        _, output = self._predict(prepared)
        return output

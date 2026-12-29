"""Camera-guided updates on disjoint pairs of overlapping windows."""

from __future__ import annotations

import logging

import torch
from torch.optim import AdamW

from vggt_long_plus_plus.config import confidence_ratio

from .consistency import consistency_loss
from .epipolar import image_epipolar_loss
from .observations import ImageMatcher

logger = logging.getLogger(__name__)


class CameraGuidedAdaptation:
    def __init__(self, adapter, config: dict, *, image_features) -> None:
        self.adapter = adapter
        settings = config["online_adaptation"]
        self.loss = settings["loss"]
        self.epipolar_weight = float(self.loss["lambda_epipolar"])
        if self.epipolar_weight:
            matching = config["image_matching"]
            self.confidence_ratio = confidence_ratio(config, "image_matching")
            self.matcher = ImageMatcher(
                adapter.device, image_features, matching["frame_interval"]
            )

        optimizer = settings["optimizer"]
        self.parameters = adapter.adaptation_parameters
        self.optimizer = AdamW(
            self.parameters,
            lr=float(optimizer["learning_rate"]),
            weight_decay=float(optimizer["weight_decay"]),
            betas=(float(optimizer["beta1"]), float(optimizer["beta2"])),
            eps=float(optimizer["eps"]),
        )

    def prepare_image_matches(self, prepared_a, prepared_b):
        if self.epipolar_weight:
            return self.matcher.prepare(prepared_a, prepared_b)

    def _step(self, loss):
        if not loss.isfinite():
            return False
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
            loss.backward()
        finally:
            torch.use_deterministic_algorithms(False)
        norms = [p.grad.norm(torch.inf) for p in self.parameters if p.grad is not None]
        if not torch.stack(norms).isfinite().all():
            return False
        self.optimizer.step()
        return True

    def adapt_pair(self, prepared_a, prepared_b, overlap, *, image_matches):
        """Return both pre-update predictions and whether AdamW took a step."""
        gradient_frames = set(overlap)
        if self.epipolar_weight:
            matches = self.matcher.to_device(image_matches)
            for first, second, _, _ in matches:
                gradient_frames.update((first, second))

        a, output_a = self.adapter.forward_for_update(prepared_a, gradient_frames)
        b, output_b = self.adapter.forward_for_update(prepared_b, gradient_frames)
        loss = consistency_loss(a, b, overlap, self.loss, metric=self.adapter.metric)
        if self.epipolar_weight:
            loss = loss + self.epipolar_weight * image_epipolar_loss(
                (a, b),
                matches,
                pixel_delta=float(self.loss["epipolar_huber_delta_px"]),
                motion_threshold=float(self.loss["epipolar_motion_threshold"]),
                confidence_threshold_ratio=self.confidence_ratio,
            )
        if self.loss["square_total"]:
            loss = 0.5 * loss.square()
        updated = self._step(loss)
        self.optimizer.zero_grad(set_to_none=True)
        if not updated:
            logger.warning(
                "ADAPT | skipped update on frames %s (non-finite loss or gradient)",
                overlap,
            )
        return (output_a, output_b), updated

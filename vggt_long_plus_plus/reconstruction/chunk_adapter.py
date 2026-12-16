from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from vggt_long_plus_plus.geometry.sim3 import Sim3

from .consistency import CameraPrediction, prediction_depth
from .inference import (
    PreparedInference,
    input_order,
    patch_grid,
    resize_image_batch,
)
from .output import ReconstructionOutput


@dataclass(frozen=True)
class NetworkOutput:
    prediction: dict
    wall_time_sec: float


def intrinsics_from_points(points):
    from vggt_long_plus_plus.models.pi3.utils.geometry import (
        recover_intrinsic_from_rays_d,
    )

    rays = torch.nn.functional.normalize(points.float(), dim=-1)
    return recover_intrinsic_from_rays_d(
        rays, force_center_principal_point=False
    ).float()


class ChunkAdapter(ABC):
    patch_size: int
    metric: bool

    def __init__(self, config, frames):
        self.frames = frames
        self.corrections = ()
        self.device = torch.device(config["system"]["device"])
        model = config["model"]
        self.image_width = int(model["image_width"])
        self.frame_order_mode = model["frame_order_mode"].lower()
        self._frame_order_seed = int(config["system"]["seed"])

    @abstractmethod
    def install_adaptation(self, config):
        """Install and return the trainable sequence corrections."""

    @abstractmethod
    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        """Predict geometry in the chunk coordinate frame."""

    def prepare_input(
        self,
        frame_ids,
        anchor_frame_id,
        *,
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
            ids, anchor_frame_id, inverse, images, cache, retain_ids, owned_ids
        )

    def infer_context(self, prepared, lock, snapshot):
        """Use the weights captured for the batch that triggered this window."""
        with lock, ExitStack() as stack:
            for i, layer in enumerate(self.corrections):
                weights = snapshot[i] if snapshot is not None else ()
                stack.enter_context(layer.use_snapshot(weights))
            return self.forward_prepared(prepared)

    def _predict(self, prepared, gradient_indices=None):
        images = prepared.images.to(
            self.device, non_blocking=prepared.images.is_pinned()
        )
        return self._run_network(prepared, images, gradient_indices)

    def forward_for_update(self, prepared, gradient_frames):
        """Keep camera gradients for the pair loss and publish detached geometry."""
        positions = prepared.positions
        indices = [positions[f] for f in sorted(gradient_frames) if f in positions]
        network = self._predict(prepared, indices)
        output = self._build_output(prepared, network)
        prediction = network.prediction
        cameras = CameraPrediction(
            positions=positions,
            image_size=output.image_size,
            camera_poses=prediction["camera_poses"],
            intrinsics=prediction["intrinsics"],
            depth_units=prediction_depth(prediction["local_points"][..., 2]),
            confidence=prediction["point_confidence"],
        )
        return cameras, output

    @torch.inference_mode()
    def forward_prepared(self, prepared: PreparedInference) -> ReconstructionOutput:
        return self._build_output(prepared, self._predict(prepared))

    @staticmethod
    def _build_output(
        prepared: PreparedInference, network: NetworkOutput
    ) -> ReconstructionOutput:
        prediction = network.prediction
        positions = prepared.positions

        def by_frame(tensor):
            values = tensor.detach().float().cpu().numpy()
            return {frame: values[index] for frame, index in positions.items()}

        poses = by_frame(prediction["camera_poses"][0])
        intrinsics = by_frame(prediction["intrinsics"][0])
        for frame, pose in poses.items():
            k = intrinsics[frame]
            if not np.isfinite(pose).all():
                raise ValueError(f"Invalid camera pose for frame {frame}")
            if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
                raise ValueError(f"Invalid camera intrinsics for frame {frame}")
            poses[frame] = Sim3.from_matrix(pose).matrix

        return ReconstructionOutput(
            frame_ids=list(prepared.frame_ids),
            anchor_frame_id=prepared.anchor_frame_id,
            local_poses=poses,
            intrinsics=intrinsics,
            depth=by_frame(prediction["local_points"][0, ..., 2]),
            depth_confidence=by_frame(prediction["point_confidence"][0]),
            wall_time_sec=network.wall_time_sec,
            motion=prediction.get("motion"),
            image_size=tuple(prepared.images.shape[-2:]),
        )

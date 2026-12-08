from __future__ import annotations

import math
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from vggt_long_plus_plus.geometry.sim3 import Sim3

from .inference import PreparedInference, by_frame, prepare_inference, restore_tensor
from .output import PinholePointMap, ReconstructionOutput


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
    pixel_limit = 255_000

    def __init__(self, config, image_provider):
        self.image_provider = image_provider
        self.device = torch.device(config["system"].get("device", "cuda"))
        model = config["model"]
        self.image_width = int(model.get("image_width", 504))
        self.frame_order_mode = str(
            model.get("frame_order_mode", "random_shuffle")
        ).lower()
        self._frame_order_seed = int(config["system"].get("seed", 0))

    @abstractmethod
    def _run_network(self, images) -> NetworkOutput:
        """Predict geometry in the chunk coordinate frame."""

    def _target_size(self, width: int, height: int) -> tuple[int, int]:
        if self.image_width == -1:
            scale = math.sqrt(self.pixel_limit / (width * height))
            scaled_width, scaled_height = width * scale, height * scale
        else:
            scaled_width = self.image_width
            scaled_height = height * self.image_width / width
        patch_width = max(1, round(scaled_width / self.patch_size))
        patch_height = max(1, round(scaled_height / self.patch_size))
        while patch_width * patch_height * self.patch_size**2 > self.pixel_limit:
            if patch_width > 1 and (
                patch_height == 1
                or patch_width / patch_height > scaled_width / scaled_height
            ):
                patch_width -= 1
            elif patch_height > 1:
                patch_height -= 1
        return patch_width * self.patch_size, patch_height * self.patch_size

    def _load_images(self, paths: list[str]):
        with Image.open(paths[0]) as first:
            target_size = self._target_size(*first.size)

        def load_image(path):
            with Image.open(path) as source:
                image = source.convert("RGB").resize(
                    target_size, Image.Resampling.LANCZOS
                )
                return np.asarray(image, dtype=np.float32) / 255.0

        with ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="model-images"
        ) as reader:
            arrays = list(reader.map(load_image, paths))
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        return tensor

    def prepare_input(
        self,
        frame_ids: list[int],
        images,
        anchor_frame_id: int,
    ) -> PreparedInference:
        return prepare_inference(
            self.image_provider,
            frame_ids,
            images,
            anchor_frame_id,
            self._load_images,
            self.device,
            frame_order_mode=self.frame_order_mode,
            # Seed each window's permutation from its identity and the run seed.
            rng=np.random.default_rng(
                np.random.SeedSequence(
                    [self._frame_order_seed, len(frame_ids), *frame_ids]
                )
            ),
        )

    @torch.no_grad()
    def forward_prepared(self, prepared: PreparedInference) -> ReconstructionOutput:
        images = prepared.images.to(
            self.device, non_blocking=prepared.images.is_pinned()
        )
        return self._build_output(prepared, self._run_network(images))

    @staticmethod
    def _build_output(
        prepared: PreparedInference, network: NetworkOutput
    ) -> ReconstructionOutput:
        frame_ids = list(prepared.frame_ids)
        prediction = network.prediction
        inverse = prepared.inverse
        poses = restore_tensor(prediction["camera_poses"][0], inverse)
        local_poses = {
            frame_id: Sim3.from_matrix(pose).matrix
            for frame_id, pose in zip(frame_ids, poses, strict=True)
        }
        intrinsics = by_frame(
            frame_ids, restore_tensor(prediction["intrinsics"][0], inverse)
        )
        depth = by_frame(
            frame_ids, restore_tensor(prediction["local_points"][0, ..., 2], inverse)
        )
        confidence = by_frame(
            frame_ids, restore_tensor(prediction["point_confidence"][0], inverse)
        )
        return ReconstructionOutput(
            frame_ids=frame_ids,
            anchor_frame_id=prepared.anchor_frame_id,
            local_poses=local_poses,
            intrinsics=intrinsics,
            depth=depth,
            depth_confidence=confidence,
            point_map=PinholePointMap(depth, intrinsics, local_poses),
            point_confidence=confidence,
            wall_time_sec=network.wall_time_sec,
            image_size=tuple(prepared.images.shape[-2:]),
        )

    def forward(
        self,
        frame_ids: list[int],
        images,
        anchor_frame_id: int,
    ) -> ReconstructionOutput:
        return self.forward_prepared(
            self.prepare_input(frame_ids, images, anchor_frame_id),
        )

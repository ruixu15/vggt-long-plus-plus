from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from vggt_long_plus_plus.geometry.sim3 import Sim3

from .inputs import PreparedInference


@dataclass
class ReconstructionOutput:
    """Camera and dense geometry produced by one reconstruction window."""

    frame_ids: list[int]
    anchor_frame_id: int
    local_poses: dict[int, np.ndarray]
    intrinsics: dict[int, np.ndarray]
    depth: dict[int, np.ndarray]
    depth_confidence: dict[int, np.ndarray]
    wall_time_sec: float = 0.0
    image_size: tuple[int, int] | None = None
    motion: dict[str, np.ndarray] | None = None

    def retain(self, frame_ids):
        """Copy selected observations, preserving this window's anchor and gauge."""

        def select(values):
            return {frame: values[frame].copy() for frame in frame_ids}

        return replace(
            self,
            frame_ids=list(frame_ids),
            local_poses=select(self.local_poses),
            intrinsics=select(self.intrinsics),
            depth=select(self.depth),
            depth_confidence=select(self.depth_confidence),
            motion=None,
        )


@dataclass(frozen=True)
class NetworkOutput:
    """Camera-to-world poses, pixel intrinsics and z-depth in model order (1, T, ...)."""

    camera_poses: torch.Tensor
    intrinsics: torch.Tensor
    depth: torch.Tensor
    confidence: torch.Tensor  # (1, T, H, W) per pixel or (1, T, 1, 1) per frame
    motion: dict[str, np.ndarray] | None = None

    def to_reconstruction(
        self, prepared: PreparedInference, elapsed: float
    ) -> ReconstructionOutput:
        positions = prepared.positions

        def by_frame(tensor):
            values = tensor[0].detach().float().cpu().numpy()
            return {frame: values[index] for frame, index in positions.items()}

        poses = by_frame(self.camera_poses)
        intrinsics = by_frame(self.intrinsics)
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
            depth=by_frame(self.depth),
            depth_confidence=by_frame(self.confidence),
            wall_time_sec=elapsed,
            motion=self.motion,
            image_size=tuple(prepared.images.shape[-2:]),
        )


def intrinsics_from_points(points):
    from vggt_long_plus_plus.models.pi3.utils.geometry import (
        recover_intrinsic_from_rays_d,
    )

    rays = torch.nn.functional.normalize(points.float(), dim=-1)
    return recover_intrinsic_from_rays_d(
        rays, force_center_principal_point=False
    ).float()

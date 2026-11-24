from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from vggt_long_plus_plus.geometry.pinhole import world_points


@dataclass
class ReconstructionOutput:
    """Camera and dense geometry produced by one reconstruction window."""

    frame_ids: list[int]
    anchor_frame_id: int
    local_poses: dict[int, np.ndarray]
    intrinsics: dict[int, np.ndarray]
    depth: dict[int, np.ndarray]
    depth_confidence: dict[int, np.ndarray]
    point_map: Mapping[int, np.ndarray]
    point_confidence: dict[int, np.ndarray]
    wall_time_sec: float = 0.0
    image_size: tuple[int, int] | None = None

    def retain(self, frame_ids):
        """Copy selected observations, preserving this window's anchor and gauge."""

        def select(values):
            return {frame: values[frame].copy() for frame in frame_ids}

        poses, intrinsics, depth, confidence = (
            select(values)
            for values in (
                self.local_poses,
                self.intrinsics,
                self.depth,
                self.depth_confidence,
            )
        )
        points = (
            PinholePointMap(depth, intrinsics, poses)
            if isinstance(self.point_map, PinholePointMap)
            else select(self.point_map)
        )
        return replace(
            self,
            frame_ids=list(frame_ids),
            local_poses=poses,
            intrinsics=intrinsics,
            depth=depth,
            depth_confidence=confidence,
            point_map=points,
            point_confidence=(
                confidence
                if self.point_confidence is self.depth_confidence
                else select(self.point_confidence)
            ),
        )


class PinholePointMap(Mapping[int, np.ndarray]):
    """Derive requested frames from depth, intrinsics and camera poses."""

    def __init__(self, depth, intrinsics, poses):
        self.depth = depth
        self.intrinsics = intrinsics
        self.poses = poses

    def __iter__(self):
        return iter(self.depth)

    def __len__(self):
        return len(self.depth)

    def __getitem__(self, frame):
        return world_points(
            self.depth[frame], self.intrinsics[frame], self.poses[frame]
        )

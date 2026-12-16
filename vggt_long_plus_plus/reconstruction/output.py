from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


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

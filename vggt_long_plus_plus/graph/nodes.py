from __future__ import annotations

from dataclasses import dataclass

from vggt_long_plus_plus.geometry.sim3 import Sim3


@dataclass
class FrameNode:
    frame_id: int
    T_sim3: Sim3
    fixed: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return ("frame", self.frame_id)

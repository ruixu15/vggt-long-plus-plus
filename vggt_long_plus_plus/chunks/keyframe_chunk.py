from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeyframeChunk:
    chunk_id: int
    selected_frame_ids: tuple[int, ...]
    anchor_frame_id: int

    @property
    def raw_frame_span(self) -> int:
        return self.selected_frame_ids[-1] - self.selected_frame_ids[0] + 1

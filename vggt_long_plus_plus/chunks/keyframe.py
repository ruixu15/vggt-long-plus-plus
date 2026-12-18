"""Form overlapping keyframe chunks from angular parallax measurements."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeyframeChunk:
    chunk_id: int
    selected_frame_ids: tuple[int, ...]
    anchor_frame_id: int


class KeyframeSelector:
    def __init__(self, *, chunk_size, overlap, angular_parallax_threshold):
        if not 0 <= overlap < chunk_size:
            raise ValueError("keyframe_chunk requires 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.threshold = angular_parallax_threshold
        self.completed = []
        self.pending = []
        self.new_keyframes = 0
        self.started = False

    def select(self, frame, parallax):
        if self.started and parallax < self.threshold:
            return False
        self.started = True
        self.pending.append(frame)
        self.new_keyframes += 1
        if len(self.pending) == self.chunk_size:
            self._emit()
        return True

    def _emit(self):
        self.completed.append(tuple(self.pending))
        self.pending = self.pending[-self.overlap :] if self.overlap else []
        self.new_keyframes = 0

    def finalize(self):
        if self.new_keyframes:
            self._emit()

    def pop_completed_window_frame_ids(self):
        windows, self.completed = self.completed, []
        return windows

from __future__ import annotations

from .local_chunk import LocalChunk, index_window_observations


def assign_canonical_owners(
    num_frames: int, windows: list[LocalChunk]
) -> dict[int, int]:
    windows_by_id = {window.chunk_id: window for window in windows}
    observations = index_window_observations(num_frames, windows)
    owners: dict[int, int] = {}
    for frame_id, chunk_ids in observations.items():
        owners[frame_id] = min(
            chunk_ids,
            key=lambda chunk_id: (
                abs(frame_id - windows_by_id[chunk_id].anchor_frame_id),
                chunk_id,
            ),
        )
    return owners

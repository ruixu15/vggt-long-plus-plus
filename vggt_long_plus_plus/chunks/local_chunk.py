from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LocalChunk:
    chunk_id: int
    start: int
    end_exclusive: int
    frame_ids: tuple[int, ...]
    anchor_frame_id: int


def build_local_chunks(
    num_frames: int,
    chunk_size: int = 20,
    overlap: int = 3,
    keep_full_size: bool = False,
) -> list[LocalChunk]:
    if num_frames <= 0:
        return []
    stride = chunk_size - overlap
    if keep_full_size:
        final_start = max(0, num_frames - chunk_size)
        starts = list(range(0, final_start + 1, stride))
        if starts[-1] != final_start:
            # Append the full tail window while preserving each regular stride.
            starts.append(final_start)
    else:
        starts = range(0, num_frames, stride)
    windows = []
    for start in starts:
        end = min(start + chunk_size, num_frames)
        ids = tuple(range(start, end))
        anchor = start + (len(ids) - 1) // 2
        windows.append(LocalChunk(len(windows), start, end, ids, anchor))
        if end == num_frames:
            break
    return windows


def index_window_observations(
    num_frames: int,
    windows: list[LocalChunk],
) -> dict[int, tuple[int, ...]]:
    observations: list[list[int]] = [[] for _ in range(num_frames)]
    for window in windows:
        for frame_id in window.frame_ids:
            observations[frame_id].append(window.chunk_id)
    return {
        frame_id: tuple(chunk_ids) for frame_id, chunk_ids in enumerate(observations)
    }


def group_frames_by_owner(owners: dict[int, int]) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = {}
    for frame_id, chunk_id in owners.items():
        grouped.setdefault(chunk_id, []).append(frame_id)
    return grouped

from dataclasses import dataclass


@dataclass(frozen=True)
class LocalChunk:
    chunk_id: int
    start: int
    end_exclusive: int
    anchor_frame_id: int
    frame_ids: tuple[int, ...]
    owned_ids: tuple[int, ...]
    next_overlap: tuple[int, ...]


def build_local_chunks(
    num_frames: int, chunk_size: int = 20, overlap: int = 3
) -> list[LocalChunk]:
    if not 0 < overlap < chunk_size:
        raise ValueError("local_chunk requires 0 < chunk_overlap < chunk_size")
    if not num_frames:
        return []
    last = max(0, num_frames - chunk_size)
    starts = [*range(0, last, chunk_size - overlap), last]
    windows = []
    first = 0
    for i, start in enumerate(starts):
        end = min(start + chunk_size, num_frames)
        frames = tuple(range(start, end))
        anchor = frames[(len(frames) - 1) // 2]
        if start == last:
            following = stop = end
        else:
            following = starts[i + 1]
            # The next owner's first frame must be shared for track transfer.
            stop = min(anchor + (following - start) // 2 + 1, end - 1)
        owned = frames[first - start : stop - start]
        shared = frames[following - start :]
        windows.append(LocalChunk(i, start, end, anchor, frames, owned, shared))
        first = stop
    return windows


def index_window_observations(
    num_frames: int, windows: list[LocalChunk]
) -> dict[int, tuple[int, ...]]:
    observations = [[] for _ in range(num_frames)]
    for window in windows:
        for frame in window.frame_ids:
            observations[frame].append(window.chunk_id)
    return {f: tuple(ids) for f, ids in enumerate(observations)}

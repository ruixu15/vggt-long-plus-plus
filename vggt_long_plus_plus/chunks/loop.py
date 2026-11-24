from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoopCandidate:
    """One SALAD proposal, ordered as later frame then earlier."""

    frame_a: int
    frame_b: int
    similarity: float


class LoopIndex:
    """Retrieve top-k matches from temporally eligible published images."""

    def __init__(self, config):
        self.top_k = int(config.get("top_k", 5))
        self.threshold = float(config.get("similarity_threshold", 0.75))
        self.separation = int(config.get("min_frame_separation", 80))
        self.index = None
        self.frame_ids = []

    def append(self, frame_ids, descriptors):
        import faiss

        if not frame_ids:
            return ()
        vectors = np.ascontiguousarray(descriptors, dtype=np.float32)
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.frame_ids.extend(frame_ids)
        proposals = []
        for start in range(0, len(frame_ids), 32):
            frames = frame_ids[start : start + 32]
            bounds = [
                bisect_left(self.frame_ids, frame - self.separation) for frame in frames
            ]
            first = bisect_right(bounds, 0)
            if first == len(frames):
                continue
            # Search a shared prefix. Overfetch by the eligibility span so that
            # filtering still retains the top-k for each frame's own history.
            end = bounds[-1]
            depth = min(end, self.top_k + end - bounds[first])
            params = faiss.SearchParameters(sel=faiss.IDSelectorRange(0, end))
            scores, neighbors = self.index.search(
                vectors[start + first : start + len(frames)], depth, params=params
            )
            for frame, eligible, values, indices in zip(
                frames[first:], bounds[first:], scores, neighbors, strict=True
            ):
                keep = indices < eligible
                for past, score in zip(
                    indices[keep][: self.top_k], values[keep][: self.top_k], strict=True
                ):
                    if score > self.threshold:
                        proposals.append(
                            LoopCandidate(frame, self.frame_ids[past], float(score))
                        )
        return tuple(proposals)


@dataclass(frozen=True)
class LoopContext:
    """Two complete local chunks reconstructed together."""

    loop_id: int
    candidate: LoopCandidate
    local_chunk_a: int
    range_a: tuple[int, int]
    local_chunk_b: int
    range_b: tuple[int, int]

    @property
    def frame_ids_a(self) -> tuple[int, ...]:
        return tuple(range(*self.range_a))

    @property
    def frame_ids_b(self) -> tuple[int, ...]:
        return tuple(range(*self.range_b))

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return self.frame_ids_a + self.frame_ids_b


class LoopSelector:
    """Propose matched context pairs and suppress verified nearby loops."""

    def __init__(self, config):
        self.chord_arc_threshold = float(config.get("chord_arc_threshold", 0.85))
        self.radius = int(config.get("nms_chunk_radius", 2))
        self.windows = []
        self.ends = []
        self.recent = []
        self.next_id = 0

    @staticmethod
    def _rank(candidate):
        return (-candidate.similarity, candidate.frame_a, candidate.frame_b)

    def observe(self, window, candidates, centers):
        """Screen the current trajectory at one representative per local context."""
        self.windows.append(window)
        self.ends.append(window.end_exclusive)
        current = len(self.windows) - 1
        peaks = {}
        for candidate in candidates:
            historical = bisect_right(self.ends, candidate.frame_b)
            if current - historical <= 1:
                continue
            if historical not in peaks or self._rank(candidate) < self._rank(
                peaks[historical]
            ):
                peaks[historical] = candidate

        if not peaks:
            return ()
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        selected = []
        for historical in sorted(peaks, key=lambda h: (-peaks[h].similarity, h)):
            length = arc[current] - arc[historical]
            chord = np.linalg.norm(centers[current] - centers[historical])
            if chord < self.chord_arc_threshold * length:
                previous = self.windows[historical]
                context = LoopContext(
                    self.next_id,
                    peaks[historical],
                    window.chunk_id,
                    (window.start, window.end_exclusive),
                    previous.chunk_id,
                    (previous.start, previous.end_exclusive),
                )
                self.next_id += 1
                selected.append(context)
        return tuple(selected)

    def redundant(self, context):
        """Called in causal order by the single backend worker."""
        self.recent = [
            previous
            for previous in self.recent
            if context.local_chunk_a - previous.local_chunk_a <= self.radius
        ]
        return any(
            abs(context.local_chunk_b - previous.local_chunk_b) <= self.radius
            for previous in self.recent
        )

    def accept(self, context):
        self.recent.append(context)


class SaladLoopDetector:
    """Retrieve causal image matches from an incremental SALAD index."""

    def __init__(self, config, image_paths):
        from vggt_long_plus_plus.models.retrieval.encoder import SaladEncoder

        self.image_paths = image_paths
        self.index = LoopIndex(config["detector"])
        self.encoder = SaladEncoder(config["detector"])
        self.loaded = False

    def observe(self, frame_ids, inference_lock):
        if not self.loaded:
            with inference_lock:
                self.encoder.load_model()
            self.loaded = True
        descriptors = self.encoder.extract_descriptors(
            [self.image_paths[f] for f in frame_ids], inference_lock
        )
        return self.index.append(frame_ids, descriptors.numpy())

    def close(self):
        self.encoder.close()

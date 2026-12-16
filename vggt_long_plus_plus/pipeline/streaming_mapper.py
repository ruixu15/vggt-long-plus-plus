"""Asynchronous depth correction and publication of the latest map revision."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Condition

from vggt_long_plus_plus.graph.depth_graph import DepthSnapshot, DepthSolver
from vggt_long_plus_plus.storage.streaming_map import (
    MapBlockWriter,
    StreamingMapReader,
    pack_geometry,
)


@dataclass(frozen=True)
class _MapUpdate:
    transforms: dict
    depth: DepthSnapshot | None
    request_id: int


class StreamingMapper:
    def __init__(self, artifacts, windows):
        self.artifacts = artifacts
        self.store = artifacts.store
        self.windows = windows
        self.solver = DepthSolver()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mapping")
        self.condition = Condition()
        self.pending = None
        self.stopping = self.finished = False
        self.request_id = self.committed_request = 0
        self.next_window = 0
        self.mapping_enabled = float(artifacts.config["mapping"]["sample_ratio"]) > 0
        self.path = artifacts.output / "stream_map.sqlite3"
        try:
            self.writer = self.executor.submit(MapBlockWriter, self.path).result()
        except BaseException:
            self.executor.shutdown(wait=True)
            raise
        artifacts.streaming_map = StreamingMapReader(self.path)
        self.worker = self.executor.submit(self._run)

    def submit(self, transforms, *, depth=None):
        with self.condition:
            if self.finished:
                self.worker.result()
            if depth is None and self.pending is not None:
                depth = self.pending.depth
            self.request_id += 1
            # Merge pending updates by keeping the latest transform per chunk.
            changes = self.pending.transforms if self.pending is not None else {}
            changes.update((w, matrix.copy()) for w, matrix in transforms.items())
            self.pending = _MapUpdate(changes, depth, self.request_id)
            self.condition.notify()

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.pending is not None or self.stopping
                    )
                    if self.pending is None:
                        return
                    update, self.pending = self.pending, None
                self._process(update)
                with self.condition:
                    self.committed_request = update.request_id
                    self.condition.notify_all()
        finally:
            try:
                self.writer.close()
            finally:
                with self.condition:
                    self.finished = True
                    self.condition.notify_all()

    def _new_geometry(self, window):
        cfg = self.artifacts.config["mapping"]
        frames = window.owned_ids
        samples = self.store.sample_point_map(
            window.chunk_id,
            frames,
            confidence_threshold_ratio=float(cfg["confidence_threshold_ratio"]),
            sample_ratio=float(cfg["sample_ratio"]),
            rng=self.artifacts.rng,
            apply_depth_alignment=False,
            static_only=self.artifacts.config["model"].get("motion", False),
        )
        colors = list(
            self.artifacts.frames.map(
                self.artifacts._sample_colors, frames, samples.values()
            )
        )
        return pack_geometry(samples, colors)

    def _process(self, update):
        corrections = {}
        window_count = max(self.next_window, max(update.transforms, default=-1) + 1)
        if update.depth is not None:
            corrections = self.solver.solve(update.depth)
            for window, values in corrections.items():
                self.store.save_depth_log_scales(window, values)

        def new_geometry():
            if not self.mapping_enabled:
                return
            for w in range(self.next_window, window_count):
                block = self._new_geometry(self.windows[w])
                if w not in corrections:
                    corrections[w] = self.store.load_depth_log_scales(
                        w, list(self.windows[w].frame_ids)
                    )
                yield w, block

        self.writer.publish(new_geometry(), corrections, update.transforms)
        self.next_window = window_count

    def flush(self):
        with self.condition:
            target = self.request_id
            self.condition.wait_for(
                lambda: self.committed_request >= target or self.finished
            )
        if self.finished:
            self.worker.result()

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify()
        try:
            self.worker.result()
        finally:
            self.executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

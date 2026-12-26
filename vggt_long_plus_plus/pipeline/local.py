from __future__ import annotations

import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

from vggt_long_plus_plus.adapters.inputs import FrameEncodingCache
from vggt_long_plus_plus.chunks.local import LocalChunk
from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.depth_alignment import align_local_depth
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.scale_graph import relative_scale_edge

logger = logging.getLogger(__name__)


def window_batches(windows, adapt):
    remaining = iter(windows)
    for window in remaining:
        if adapt and len(window.next_overlap) >= 2:
            yield (window, next(remaining)), window.next_overlap
        else:
            yield (window,), ()


class LocalReconstructor:
    """Overlap input preparation with inference and publish windows in order."""

    def __init__(self, adapter, store, config, inference_lock, adaptation):
        self.adapter = adapter
        self.store = store
        self.inference_lock = inference_lock
        self.adaptation = adaptation
        self.capture_weights = adaptation is not None and (
            config["keyframe_chunk"]["use_adapted_weights"]
            or config["loop_chunk"]["use_adapted_weights"]
        )
        self.encoding_cache = FrameEncodingCache()
        alignment = config["alignment"]
        self.use_local_edges = alignment["scale"]["local_local"]["enabled"]
        self.use_scale_confidence = alignment["scale"][
            "use_depth_confidence_intersection"
        ]
        self.confidence_ratio = alignment["confidence_threshold_ratio"]
        self.depth_alignment = alignment["depth"]

    def _prepare(self, batch):
        windows, shared = batch
        inputs = tuple(
            self.adapter.prepare_input(
                w.frame_ids,
                w.anchor_frame_id,
                cache=self.encoding_cache,
                owned_ids=w.owned_ids,
                retain_ids=w.next_overlap,
            )
            for w in windows
        )
        matches = self.adaptation.prepare_image_matches(*inputs) if shared else None
        return windows, shared, inputs, matches

    def _infer(self, pending):
        windows, shared, inputs, matches = pending.result()
        with self.inference_lock:
            if shared:
                outputs, adapted = self.adaptation.adapt_pair(
                    *inputs, shared, image_matches=matches
                )
            else:
                outputs = (self.adapter.forward_prepared(inputs[0]),)
                adapted = False
            weights = self.adapter.snapshot() if self.capture_weights else None
        return windows, outputs, adapted, weights

    def _outputs(self, windows):
        batches = window_batches(windows, self.adaptation is not None)
        with (
            ThreadPoolExecutor(1, thread_name_prefix="local-inputs") as cpu,
            ThreadPoolExecutor(1, thread_name_prefix="local-model") as model,
        ):

            def submit(batch):
                return model.submit(self._infer, cpu.submit(self._prepare, batch))

            pending = deque(submit(batch) for batch in islice(batches, 2))
            while pending:
                group, outputs, adapted, weights = pending.popleft().result()
                if (batch := next(batches, None)) is not None:
                    pending.append(submit(batch))
                for window, output in zip(group, outputs, strict=True):
                    yield window, output, adapted, weights
                del outputs, output

    def _transition(self, previous_window, previous, window, output):
        shared = previous_window.next_overlap
        edge = relative_scale_edge(
            ("local", previous_window.chunk_id),
            ("local", window.chunk_id),
            previous.depth,
            output.depth,
            confidence=(previous.depth_confidence, output.depth_confidence)
            if self.use_scale_confidence
            else None,
            confidence_threshold_ratio=self.confidence_ratio,
        )
        registration = camera_registration(
            [output.local_poses[frame] for frame in shared],
            [previous.local_poses[frame] for frame in shared],
            float(np.exp(-edge.log_ratio)),
        )
        return edge, registration

    def run(self, windows: list[LocalChunk], consume_output) -> None:
        started = time.perf_counter()
        transform = Sim3.identity()
        previous = previous_window = None
        previous_layers = None
        forwards = updates = 0
        logger.info("Local reconstruction: %d chunks", len(windows))
        for window, output, adapted, weights in self._outputs(windows):
            forwards += 1
            updates += int(adapted)
            edge = registration = None
            if previous is not None:
                edge, registration = self._transition(
                    previous_window, previous, window, output
                )
                transform = transform.compose(registration)
            layers = None
            if self.depth_alignment["enabled"]:
                layers = align_local_depth(
                    window.chunk_id,
                    output,
                    previous,
                    previous_layers,
                    registration.scale if registration else 1.0,
                    self.depth_alignment,
                    self.confidence_ratio,
                )
            self.store.save(window.chunk_id, output, layers.frames if layers else None)
            logger.info(
                f"LOCAL | window={window.chunk_id + 1}/{len(windows)} "
                f"frames={window.start}:{window.end_exclusive} "
                f"infer={output.wall_time_sec:.2f}s adapted={adapted}",
            )
            consume_output(
                window,
                output,
                transform,
                edge if self.use_local_edges else None,
                layers,
                registration,
                weights,
            )
            if window.next_overlap:
                shared = window.next_overlap
                previous_window, previous = window, output.retain(shared)
                previous_layers = layers.retain(shared) if layers is not None else None
            del output, layers
        logger.info(
            f"LOCAL | done forwards={forwards} updates={updates // 2} elapsed={time.perf_counter() - started:.1f}s",
        )

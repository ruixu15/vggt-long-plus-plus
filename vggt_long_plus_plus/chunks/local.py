from __future__ import annotations

import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import islice

import numpy as np

from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.depth_alignment import align_local_depth
from vggt_long_plus_plus.geometry.scale_measurement import (
    get_scale_confidence_threshold_ratio,
)
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.scale_graph import relative_scale_edge
from vggt_long_plus_plus.reconstruction.frame_encoding_cache import FrameEncodingCache

from .local_chunk import LocalChunk

logger = logging.getLogger(__name__)


def window_batches(windows, size, adapt):
    """Yield disjoint window pairs for adaptation and single windows for inference."""
    index = 0
    while index < len(windows):
        first = windows[index]
        if adapt and index + 1 < len(windows):
            second = windows[index + 1]
            shared = sorted(set(first.frame_ids).intersection(second.frame_ids))
            if (
                len(first.frame_ids) == len(second.frame_ids) == size
                and len(shared) >= 3
            ):
                yield (first, second), shared
                index += 2
                continue
        yield (first,), ()
        index += 1


def _next_overlap(window, windows):
    next_id = window.chunk_id + 1
    if next_id == len(windows):
        return ()
    return tuple(range(windows[next_id].start, window.end_exclusive))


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
        self.size = config["local_chunk"]["chunk_size"]
        self.ff_enabled = config["alignment"]["scale"]["local_local"]["enabled"]
        self.confidence_ratio = get_scale_confidence_threshold_ratio(config)
        self.depth_alignment = config["alignment"]["depth"]

    def _prepare(self, batch, sequence):
        windows, shared = batch
        inputs = tuple(
            self.adapter.prepare_input(
                w.frame_ids,
                w.anchor_frame_id,
                cache=self.encoding_cache,
                retain_ids=_next_overlap(w, sequence),
            )
            for w in windows
        )
        matches = self.adaptation.prepare_image_matches(*inputs) if shared else None
        return windows, shared, inputs, matches

    def _infer(self, pending):
        windows, shared, inputs, matches = pending.result()
        with self.inference_lock:
            if shared:
                outputs = self.adaptation.adapt_pair(
                    *inputs, shared, image_matches=matches
                )
            else:
                outputs = (self.adapter.forward_prepared(inputs[0]),)
            # Capture this batch's weights before the next local update.
            weights = self.adaptation.snapshot() if self.capture_weights else None
        return windows, outputs, weights

    def _outputs(self, windows):
        batches = window_batches(windows, self.size, self.adaptation is not None)
        with (
            ThreadPoolExecutor(1, thread_name_prefix="local-inputs") as cpu,
            ThreadPoolExecutor(1, thread_name_prefix="local-model") as model,
        ):

            def submit(batch):
                return model.submit(
                    self._infer, cpu.submit(self._prepare, batch, windows)
                )

            pending = deque(submit(batch) for batch in islice(batches, 2))
            while pending:
                group, outputs, weights = pending.popleft().result()
                if (batch := next(batches, None)) is not None:
                    pending.append(submit(batch))
                for window, output in zip(group, outputs, strict=True):
                    yield window, output, len(group) == 2, weights
                del outputs, output

    def _transition(self, previous_window, previous, window, output):
        shared = tuple(sorted(set(previous.frame_ids) & set(output.frame_ids)))
        maps_a, maps_b = (prediction.depth for prediction in (previous, output))
        edge = relative_scale_edge(
            ("local", previous_window.chunk_id),
            ("local", window.chunk_id),
            maps_a,
            maps_b,
            "local_local",
            confidence=(previous.depth_confidence, output.depth_confidence),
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
        logger.info(
            f"Local reconstruction: {len(windows)} chunks",
        )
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
            align_depth = self.depth_alignment.get("enabled", False)
            if align_depth:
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
                edge if self.ff_enabled else None,
                layers,
                registration,
                weights,
            )
            if window.chunk_id + 1 < len(windows):
                shared = _next_overlap(window, windows)
                previous_window, previous = window, output.retain(shared)
                previous_layers = (
                    replace(
                        layers,
                        frames={frame: layers.frames[frame] for frame in shared},
                        temporal_edges=(),
                        inter_edges=(),
                    )
                    if layers is not None
                    else None
                )
            del output, layers
        logger.info(
            f"LOCAL | done forwards={forwards} updates={updates // 2} elapsed={time.perf_counter() - started:.1f}s",
        )

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace

import numpy as np

from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.depth_alignment import align_local_depth
from vggt_long_plus_plus.geometry.scale_measurement import (
    get_scale_confidence_threshold_ratio,
)
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.scale_graph import relative_scale_edge

from .local_chunk import LocalChunk

logger = logging.getLogger(__name__)


class LocalReconstructor:
    """Infer disjoint window pairs and publish each window exactly once."""

    def __init__(
        self,
        adapter,
        store,
        config: dict,
        inference_lock=None,
        self_tuner=None,
        require_depth_layers=False,
        map_alignment=None,
        snapshot_weights=None,
    ):
        self.adapter = adapter
        self.store = store
        self.config = config
        self.inference_lock = inference_lock
        self.self_tuner = self_tuner
        scale_config = config.get("alignment", {}).get("scale", {})
        self.ff_enabled = scale_config.get("local_local", {}).get("enabled", True)
        self.confidence_ratio = get_scale_confidence_threshold_ratio(config)
        self.depth_alignment = config.get("alignment", {}).get("depth", {})
        self.require_depth_layers = require_depth_layers
        self.map_alignment = map_alignment
        self.snapshot_weights = snapshot_weights
        self.published_weights = None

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

    def _prepare_batch(self, windows, index):
        """Prepare one inference window or online adaptation pair on the CPU."""
        size = self.config["local_chunk"]["chunk_size"]
        first = windows[index]
        second = windows[index + 1] if index + 1 < len(windows) else None
        shared = sorted(set(first.frame_ids) & set(second.frame_ids)) if second else []
        paired = (
            self.self_tuner is not None
            and second is not None
            and len(first.frame_ids) == len(second.frame_ids) == size
            and len(shared) >= 3
        )
        batch = (first, second) if paired else (first,)
        prepared = tuple(
            self.adapter.prepare_input(
                list(window.frame_ids), None, window.anchor_frame_id
            )
            for window in batch
        )
        matches = self.self_tuner.prepare_image_matches(*prepared) if paired else None
        return batch, prepared, shared, matches

    def _inference_batches(self, windows):
        """Prepare inputs while the preceding batch runs on the model worker."""
        guard = self.inference_lock or nullcontext()
        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="local-inputs"
        ) as worker:
            index = 0
            pending = (
                worker.submit(self._prepare_batch, windows, index) if windows else None
            )
            while pending is not None:
                batch, prepared, shared, image_matches = pending.result()
                next_index = index + len(batch)
                pending = (
                    worker.submit(self._prepare_batch, windows, next_index)
                    if next_index < len(windows)
                    else None
                )
                first = batch[0]
                if len(batch) == 2:
                    second = batch[1]
                    with guard:
                        output_a, output_b = self.self_tuner.adapt_pair(
                            *prepared,
                            shared,
                            image_matches=image_matches,
                        )
                        weights = (
                            self.snapshot_weights() if self.snapshot_weights else None
                        )
                    del prepared, image_matches
                    yield (
                        (
                            (
                                first,
                                output_a,
                                True,
                                index // 2,
                                2,
                            ),
                            (second, output_b, True, index // 2, 0),
                        ),
                        weights,
                    )
                    del output_a, output_b
                else:
                    with guard:
                        output = self.adapter.forward_prepared(prepared[0])
                        weights = (
                            self.snapshot_weights() if self.snapshot_weights else None
                        )
                    del prepared, image_matches
                    yield ((first, output, False, index // 2, 1),), weights
                    del output
                index = next_index

    def _outputs(self, windows):
        """Overlap one model batch with ordered CPU geometry and publication."""
        batches = self._inference_batches(windows)
        try:
            with ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="local-model"
            ) as worker:
                pending = worker.submit(next, batches, None)
                while (batch := pending.result()) is not None:
                    outputs, self.published_weights = batch
                    pending = worker.submit(next, batches, None)
                    yield from outputs
        finally:
            batches.close()

    def run(self, windows: list[LocalChunk], consume_output) -> None:
        started = time.perf_counter()
        transform = Sim3.identity()
        previous = previous_window = None
        previous_layers = None
        forwards = 0
        logger.info(
            f"Local reconstruction: {len(windows)} chunks",
        )
        for window, output, adapted, pair_id, forward_count in self._outputs(windows):
            forwards += forward_count
            edge = registration = None
            if previous is not None:
                edge, registration = self._transition(
                    previous_window, previous, window, output
                )
                transform = transform.compose(registration)
            layers = None
            align_depth = self.depth_alignment.get("enabled", False)
            if align_depth or self.require_depth_layers:
                layers = align_local_depth(
                    window.chunk_id,
                    output,
                    previous,
                    previous_layers if align_depth else None,
                    registration.scale if registration else 1.0,
                    self.depth_alignment,
                    self.confidence_ratio,
                )
            map_window = (
                self.map_alignment.prepare_local(window, output, registration)
                if self.map_alignment is not None
                else None
            )
            self.store.save(window.chunk_id, output)
            if layers is not None:
                self.store.save_depth_alignment(window.chunk_id, layers.frames)
            logger.info(
                f"LOCAL | window={window.chunk_id + 1}/{len(windows)} "
                f"frames={window.start}:{window.end_exclusive} infer={output.wall_time_sec:.2f}s adapted={adapted}",
            )
            consume_output(
                window,
                output,
                transform,
                edge if self.ff_enabled else None,
                layers,
                map_window,
            )
            if window.chunk_id + 1 < len(windows):
                shared = sorted(
                    set(output.frame_ids) & set(windows[window.chunk_id + 1].frame_ids)
                )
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
            f"LOCAL | done forwards={forwards} elapsed={time.perf_counter() - started:.1f}s",
        )

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from itertools import pairwise
from threading import Lock

import numpy as np

from vggt_long_plus_plus.chunks.keyframe_chunk import KeyframeChunk
from vggt_long_plus_plus.geometry.affine_alignment import CalibratedChunk
from vggt_long_plus_plus.geometry.depth_alignment import (
    RegionalContext,
    RegionFactors,
    build_regional_context,
    shared_depth_edges,
)
from vggt_long_plus_plus.geometry.scale_measurement import (
    get_scale_confidence_threshold_ratio,
)
from vggt_long_plus_plus.graph.depth_graph import RegionalDepthGraph
from vggt_long_plus_plus.graph.scale_graph import (
    ScaleEdge,
    ScaleFactorGraph,
    relative_scale_edge,
)
from vggt_long_plus_plus.reconstruction.inference import resize_image_batch
from vggt_long_plus_plus.reconstruction.lora import (
    LoRASnapshot,
    inference_weight_context,
)

from .depth import (
    LocalObservations,
    local_depth_edges,
    resize_maps,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeyframeTask:
    window: KeyframeChunk
    lora_snapshot: LoRASnapshot | None = None


@dataclass(frozen=True)
class KeyframeResult:
    chunk_id: int
    scale_edges: tuple[ScaleEdge, ...]
    depth_factors: RegionFactors | None = None
    calibrated_window: CalibratedChunk | None = None


class ScaleGraphAlignment:
    """Infer on the backend worker; commit and optimize on the sole graph writer."""

    def __init__(
        self,
        config: dict,
        store,
        scale_graph: ScaleFactorGraph,
        *,
        depth_graph: RegionalDepthGraph | None,
        map_alignment=None,
        loop_backend=None,
        streaming_mapper=None,
    ) -> None:
        self.config = config
        self.store = store
        self.scale_graph = scale_graph
        self.previous_window: (
            tuple[
                int,
                dict[int, np.ndarray],
                dict[int, np.ndarray] | None,
            ]
            | None
        ) = None
        self.previous_depth: (
            tuple[RegionalContext, dict[int, np.ndarray], dict[int, np.ndarray]] | None
        ) = None
        self.committed_windows = 0
        self.optimization_id = 0
        self.map_alignment = map_alignment
        self.streaming_mapper = streaming_mapper
        self.loop_backend = loop_backend
        self.depth_scales = {}
        self.depth_graph = depth_graph

    def add_local_node(
        self,
        chunk_id: int,
        log_scale: float = 0.0,
        edge: ScaleEdge | None = None,
        depth_factors=None,
    ) -> None:
        self.scale_graph.add_local_node(chunk_id, log_scale, edge)
        if depth_factors is not None:
            self.depth_graph.add_window(depth_factors)

    def infer(
        self,
        adapter,
        inference_lock: Lock,
        task: KeyframeTask,
        observation_chunk_ids: dict[int, tuple[int, ...]],
    ) -> KeyframeResult:
        window = task.window
        selected_frame_ids = list(window.selected_frame_ids)
        prepared = adapter.prepare_input(
            selected_frame_ids, None, window.anchor_frame_id
        )
        input_width = self.config.get("keyframe_chunk", {}).get("input_width")
        if input_width is not None:
            patch = getattr(adapter, "patch_size", 14)
            prepared = replace(
                prepared,
                images=resize_image_batch(
                    prepared.images,
                    round(input_width / patch) * patch,
                    patch_size=patch,
                ),
            )
        use_adapted_weights = bool(
            self.config.get("keyframe_chunk", {}).get("use_adapted_weights", True)
        )
        with inference_lock:
            with inference_weight_context(
                adapter,
                use_adapted_weights=use_adapted_weights,
                snapshot=task.lora_snapshot,
            ):
                output = adapter.forward_prepared(prepared)
        scale_cfg = self.config.get("alignment", {}).get("scale", {})
        scale_maps = output.depth
        use_depth_confidence = bool(
            scale_cfg.get("use_depth_confidence_intersection", False)
        )
        confidence_ratio = get_scale_confidence_threshold_ratio(self.config)
        observations = (
            LocalObservations(self.store)
            if self.depth_graph is not None
            else self.store
        )
        scale_edges = self._local_scale_edges(
            window,
            output,
            observation_chunk_ids,
            observations,
            use_depth_confidence=use_depth_confidence,
            confidence_threshold_ratio=confidence_ratio,
            scale_maps=scale_maps,
        )
        if self.previous_window is not None and (
            self.previous_window[1].keys() & scale_maps.keys()
        ):
            previous_chunk_id, previous_scale_maps, previous_confidence = (
                self.previous_window
            )
            scale_edges += (
                relative_scale_edge(
                    ("keyframe", previous_chunk_id),
                    ("keyframe", window.chunk_id),
                    previous_scale_maps,
                    scale_maps,
                    "keyframe_keyframe",
                    confidence=(
                        (previous_confidence, output.depth_confidence)
                        if use_depth_confidence
                        else None
                    ),
                    confidence_threshold_ratio=confidence_ratio,
                ),
            )
        overlap = int(self.config.get("keyframe_chunk", {}).get("chunk_overlap", 0))
        retained_ids = selected_frame_ids[-overlap:] if overlap else []
        # Give retained overlap frames their own storage and release the batch.
        self.previous_window = (
            (
                window.chunk_id,
                {frame_id: scale_maps[frame_id].copy() for frame_id in retained_ids},
                {
                    frame_id: output.depth_confidence[frame_id].copy()
                    for frame_id in retained_ids
                }
                if use_depth_confidence
                else None,
            )
            if retained_ids
            else None
        )

        depth_factors = (
            self._depth_factors(window, output, scale_edges, observations)
            if self.depth_graph is not None
            else None
        )
        result = KeyframeResult(
            window.chunk_id,
            scale_edges,
            depth_factors,
            CalibratedChunk.from_output(("keyframe", window.chunk_id), output)
            if self.config.get("alignment", {}).get("calibration", False)
            else None,
        )
        logger.info(
            f"Keyframe chunk {window.chunk_id}: {len(selected_frame_ids)} frames, {len(scale_edges)} scale constraints",
        )
        return result

    def commit(self, result: KeyframeResult) -> None:
        self.scale_graph.add_keyframe_node(result.chunk_id, result.scale_edges)
        if result.depth_factors is not None:
            self.depth_graph.add_window(result.depth_factors)
        if self.map_alignment is not None:
            self.map_alignment.add_calibration(result.calibrated_window)
        self.committed_windows += 1
        logger.info(
            f"KEYFRAME | window={result.chunk_id} committed "
            f"total={self.committed_windows} "
            f"scale_factors={len(self.scale_graph.edges)}",
        )
        cadence = int(
            self.config.get("alignment", {})
            .get("scale", {})
            .get("optimize_every_keyframe", 1)
        )
        if cadence > 0 and self.committed_windows % cadence == 0:
            self.optimize("keyframe")
        elif self.map_alignment is not None:
            self.map_alignment.update("keyframe")

    def optimize(self, trigger: str) -> None:
        """Update alignment, solving the main scale graph on keyframe integration and finalization."""
        optimization_id = self.optimization_id
        self.optimization_id += 1

        solve_scale = trigger in {"keyframe", "final"}
        if solve_scale:
            self._optimize_scale(trigger, optimization_id)
        if self.map_alignment is not None:
            transforms = self.map_alignment.transforms_at_scales(
                self.scale_graph.local_scales
            )
            if self.loop_backend is not None:
                transforms = self.loop_backend.refine(transforms)
            self.map_alignment.synchronize(transforms, trigger)
        if self.depth_graph is not None:
            self._optimize_depth()
        elif self.streaming_mapper is not None:
            self.streaming_mapper.submit(self.map_alignment.take_world_updates())
        if trigger == "final" and self.streaming_mapper is not None:
            self.streaming_mapper.flush()

    def _optimize_scale(self, trigger, optimization_id):
        logger.info(
            f"SCALE | optimize id={optimization_id} trigger={trigger} "
            f"local_nodes={len(self.scale_graph.local_scales)} "
            f"keyframe_nodes={len(self.scale_graph.keyframe_scales)} "
            f"factors={len(self.scale_graph.edges)}",
        )
        started = time.perf_counter()
        result = self.scale_graph.optimize()
        elapsed_sec = time.perf_counter() - started
        logger.info(
            f"SCALE | done id={optimization_id} "
            f"cost={result.cost_before:.3g}->{result.cost_after:.3g} "
            f"iterations={result.iterations} converged={result.converged} "
            f"elapsed={elapsed_sec:.2f}s",
        )

    def _optimize_depth(self):
        if self.loop_backend is not None and self.loop_backend.loop_scale_edges:
            self.depth_scales = self.scale_graph.conditioned_scales(
                {
                    w: float(np.log(transform.scale))
                    for w, transform in self.map_alignment.transforms.items()
                },
                self.loop_backend.loop_scale_edges,
            )
        else:
            connected = self.scale_graph.gauge_component()
            self.depth_scales = {
                key: value
                for key, value in self.scale_graph.values.items()
                if key in connected
            }
        if self.streaming_mapper is not None:
            self.streaming_mapper.submit(
                self.map_alignment.take_world_updates(),
                graph=self.depth_graph.snapshot(),
                scales=self.depth_scales,
            )
            return
        corrections = self.depth_graph.solve(self.depth_scales)
        for chunk_id, values in corrections.items():
            self.store.save_depth_log_scales(chunk_id, values)

    def _depth_factors(self, window, output, scale_edges, observations):

        settings = self.config.get("alignment", {}).get("depth", {})
        confidence_ratio = get_scale_confidence_threshold_ratio(self.config)
        layers = build_regional_context(
            ("keyframe", window.chunk_id),
            output,
            settings,
            confidence_ratio,
            temporal_pairs=pairwise(sorted(output.frame_ids)),
        )
        options = {
            "confidence_threshold_ratio": confidence_ratio,
        }
        edges = []
        if self.previous_depth is not None:
            previous, depth, confidence = self.previous_depth
            edges.extend(
                shared_depth_edges(
                    previous,
                    layers,
                    depth,
                    output.depth,
                    (confidence, output.depth_confidence),
                    **options,
                )
            )
        for edge in scale_edges:
            if edge.semantic_type != "local_keyframe":
                continue
            chunk_id, frame_ids = edge.node_a[1], list(edge.frame_ids)
            edges.extend(
                local_depth_edges(
                    observations,
                    chunk_id,
                    layers,
                    output,
                    [(frame, frame) for frame in frame_ids],
                    **options,
                )
            )
        layers.inter_edges = tuple(edges)
        factors = layers.factors()
        overlap = self.config.get("keyframe_chunk", {}).get("chunk_overlap", 0)
        retained = list(window.selected_frame_ids[-overlap:]) if overlap else []
        # Reuse scale-cache arrays when possible; keep only the next overlap.
        self.previous_depth = (
            (
                RegionalContext(
                    layers.key, {f: layers.frames[f] for f in retained}, (), ()
                ),
                self.previous_window[1],
                self.previous_window[2]
                if self.previous_window[2] is not None
                else {f: output.depth_confidence[f].copy() for f in retained},
            )
            if retained
            else None
        )
        return factors

    def _local_scale_edges(
        self,
        window: KeyframeChunk,
        output,
        observation_chunk_ids: dict[int, tuple[int, ...]],
        observations,
        *,
        use_depth_confidence: bool,
        confidence_threshold_ratio: float,
        scale_maps: dict,
    ) -> tuple[ScaleEdge, ...]:
        grouped: dict[int, list[int]] = {}
        for frame_id in window.selected_frame_ids:
            for chunk_id in observation_chunk_ids[frame_id]:
                grouped.setdefault(chunk_id, []).append(frame_id)
        edges = []
        for chunk_id, frame_ids in sorted(grouped.items()):
            local_maps = resize_maps(
                observations.load_field(chunk_id, "depth", frame_ids),
                output.image_size,
            )
            confidence = (
                resize_maps(
                    observations.load_field(chunk_id, "depth_confidence", frame_ids),
                    output.image_size,
                )
                if use_depth_confidence
                else None
            )
            edges.append(
                relative_scale_edge(
                    ("local", chunk_id),
                    ("keyframe", window.chunk_id),
                    local_maps,
                    scale_maps,
                    "local_keyframe",
                    confidence=(confidence, output.depth_confidence)
                    if use_depth_confidence
                    else None,
                    confidence_threshold_ratio=confidence_threshold_ratio,
                )
            )
            # Only raw task observations are retained; release resized maps.
            del local_maps, confidence
        return tuple(edges)

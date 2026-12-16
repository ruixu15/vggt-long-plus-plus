from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from itertools import pairwise
from threading import Lock

import numpy as np

from vggt_long_plus_plus.chunks.keyframe_chunk import KeyframeChunk
from vggt_long_plus_plus.geometry.affine_alignment import CalibratedChunk
from vggt_long_plus_plus.geometry.depth_alignment import (
    RegionFactors,
    build_regional_context,
    shared_depth_edges,
)
from vggt_long_plus_plus.graph.depth_graph import RegionalDepthGraph
from vggt_long_plus_plus.graph.scale_graph import (
    ScaleEdge,
    ScaleFactorGraph,
    relative_scale_edge,
)
from vggt_long_plus_plus.reconstruction.corrections import WeightSnapshot
from vggt_long_plus_plus.reconstruction.frame_encoding_cache import FrameEncodingCache

from .depth import (
    LocalObservations,
    local_depth_edges,
    resize_maps,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeyframeTask:
    window: KeyframeChunk
    weights: WeightSnapshot | None = None


@dataclass(frozen=True)
class KeyframeResult:
    chunk_id: int
    scale_edges: tuple[ScaleEdge, ...]
    depth_factors: RegionFactors | None = None
    calibrated_window: CalibratedChunk | None = None


class ScaleGraphAlignment:
    """Estimate keyframe constraints and integrate them into the scale graph."""

    def __init__(
        self,
        config: dict,
        store,
        scale_graph: ScaleFactorGraph,
        *,
        depth_graph: RegionalDepthGraph | None,
        map_alignment,
        loop_backend,
        streaming_mapper,
    ) -> None:
        self.config = config
        self.store = store
        self.scale_graph = scale_graph
        self.encoding_cache = FrameEncodingCache()
        self.previous = None
        alignment = config["alignment"]
        self.confidence_ratio = alignment["confidence_threshold_ratio"]
        self.use_confidence = alignment["scale"]["use_depth_confidence_intersection"]
        self.committed_windows = 0
        self.optimization_id = 0
        self.map_alignment = map_alignment
        self.streaming_mapper = streaming_mapper
        self.loop_backend = loop_backend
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
        selected_frame_ids = window.selected_frame_ids
        settings = self.config["keyframe_chunk"]
        overlap = settings["chunk_overlap"]
        retained_ids = selected_frame_ids[-overlap:] if overlap else ()
        prepared = adapter.prepare_input(
            selected_frame_ids,
            window.anchor_frame_id,
            input_width=settings["input_width"],
            cache=self.encoding_cache,
            retain_ids=retained_ids,
        )
        output = adapter.infer_context(prepared, inference_lock, task.weights)
        observations = (
            LocalObservations(self.store)
            if self.depth_graph is not None
            else self.store
        )
        scale_edges = self._local_scale_edges(
            window, output, observation_chunk_ids, observations
        )
        layers = (
            self._depth_layers(window, output, scale_edges, observations)
            if self.depth_graph is not None
            else None
        )
        if self.previous is not None:
            previous_id, previous, _ = self.previous
            scale_edges += (
                relative_scale_edge(
                    ("keyframe", previous_id),
                    ("keyframe", window.chunk_id),
                    previous.depth,
                    output.depth,
                    confidence=(previous.depth_confidence, output.depth_confidence)
                    if self.use_confidence
                    else None,
                    confidence_threshold_ratio=self.confidence_ratio,
                ),
            )
        if retained_ids:
            self.previous = (
                window.chunk_id,
                output.retain(retained_ids),
                layers.retain(retained_ids) if layers is not None else None,
            )
        result = KeyframeResult(
            window.chunk_id,
            scale_edges,
            layers.factors() if layers is not None else None,
            CalibratedChunk.from_output(("keyframe", window.chunk_id), output)
            if self.config["alignment"]["calibration"]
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
        self.map_alignment.add_calibration(result.calibrated_window)
        self.committed_windows += 1
        logger.info(
            f"KEYFRAME | window={result.chunk_id} committed "
            f"total={self.committed_windows} "
            f"scale_factors={len(self.scale_graph.edges)}",
        )
        cadence = self.config["alignment"]["scale"]["optimize_every_keyframe"]
        if cadence > 0 and self.committed_windows % cadence == 0:
            self.optimize("keyframe")
        else:
            self.map_alignment.update()

    def optimize(self, trigger: str) -> None:
        """Reuse current window scales on loop closure."""
        if trigger in {"keyframe", "final"}:
            self._optimize_scale(trigger, self.optimization_id)
            self.optimization_id += 1
        transforms = self.map_alignment.transforms_at_scales(
            self.scale_graph.local_scales
        )
        self.map_alignment.synchronize(self.loop_backend.refine(transforms))
        depth = (
            self.depth_graph.snapshot(self._depth_scales())
            if self.depth_graph is not None
            else None
        )
        self.streaming_mapper.submit(
            self.map_alignment.take_world_updates(), depth=depth
        )
        if trigger == "final":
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

    def _depth_scales(self):
        if self.loop_backend.loop_scale_edges:
            return self.scale_graph.conditioned_scales(
                {
                    w: float(np.log(transform.scale))
                    for w, transform in self.map_alignment.transforms.items()
                },
                self.loop_backend.loop_scale_edges,
            )
        return self.scale_graph.aligned_scales()

    def _depth_layers(self, window, output, scale_edges, observations):
        layers = build_regional_context(
            ("keyframe", window.chunk_id),
            output,
            self.config["alignment"]["depth"],
            self.confidence_ratio,
            temporal_pairs=pairwise(sorted(output.frame_ids)),
        )
        edges = []
        if self.previous is not None:
            _, previous, previous_layers = self.previous
            edges.extend(
                shared_depth_edges(
                    previous_layers,
                    layers,
                    previous.depth,
                    output.depth,
                    (previous.depth_confidence, output.depth_confidence),
                    confidence_threshold_ratio=self.confidence_ratio,
                )
            )
        for edge in scale_edges:
            edges.extend(
                local_depth_edges(
                    observations,
                    edge.node_a[1],
                    layers,
                    output,
                    [(f, f) for f in edge.frame_ids],
                    confidence_threshold_ratio=self.confidence_ratio,
                )
            )
        layers.inter_edges = tuple(edges)
        return layers

    def _local_scale_edges(
        self,
        window: KeyframeChunk,
        output,
        observation_chunk_ids: dict[int, tuple[int, ...]],
        observations,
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
                if self.use_confidence
                else None
            )
            edges.append(
                relative_scale_edge(
                    ("local", chunk_id),
                    ("keyframe", window.chunk_id),
                    local_maps,
                    output.depth,
                    confidence=(confidence, output.depth_confidence)
                    if self.use_confidence
                    else None,
                    confidence_threshold_ratio=self.confidence_ratio,
                )
            )
            del local_maps, confidence
        return tuple(edges)

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import numpy as np

from vggt_long_plus_plus.adaptation.corrections import WeightSnapshot
from vggt_long_plus_plus.chunks.loop import (
    LoopContext,
    LoopSelector,
    SaladLoopDetector,
)
from vggt_long_plus_plus.geometry.affine_alignment import CalibratedChunk
from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.depth_alignment import (
    RegionFactors,
    build_regional_context,
)
from vggt_long_plus_plus.geometry.matching import (
    load_gray_image,
    mutual_sift_matches,
    relative_rotation_from_matches,
)
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.depth_graph import RegionalDepthGraph
from vggt_long_plus_plus.graph.pose_graph import PoseEdge, PoseGraph
from vggt_long_plus_plus.graph.scale_graph import ScaleEdge, relative_scale_edge

from .depth import LocalObservations, local_depth_edges

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoopConstraint:
    measurement: Sim3
    scale_edges: tuple[ScaleEdge, ...]
    depth_factors: RegionFactors | None
    calibrated_window: CalibratedChunk | None = None


@dataclass(frozen=True)
class LoopGeometry:
    image_sizes: tuple[tuple[int, int], tuple[int, int]]
    intrinsics: tuple[np.ndarray, np.ndarray]
    relative_rotation: np.ndarray


@dataclass(frozen=True)
class LoopTask:
    window: LoopContext
    trigger_local_chunk: int
    geometry: LoopGeometry
    weights: WeightSnapshot | None = None


@dataclass(frozen=True)
class LoopResult:
    window: LoopContext
    constraint: LoopConstraint


class LoopAlignment:
    def __init__(
        self,
        config: dict,
        frames,
        store,
        *,
        map_alignment,
        observation_chunk_ids,
        image_features,
        depth_graph: RegionalDepthGraph | None,
    ) -> None:
        self.config = config
        self.frames = frames
        self.store = store
        self.depth_graph = depth_graph
        self.detector = None
        self.constraints = []
        self.loop_scale_edges = []
        self.map_alignment = map_alignment
        self.observation_chunk_ids = observation_chunk_ids
        self.image_features = image_features
        alignment = config["alignment"]
        self.use_scale_confidence = alignment["scale"][
            "use_depth_confidence_intersection"
        ]
        self.confidence_ratio = alignment["confidence_threshold_ratio"]
        self.detector_config = config["loop_chunk"]["detector"]
        self.selector = LoopSelector(self.detector_config)
        self.rotation_threshold_deg = float(
            self.detector_config["rotation_threshold_deg"]
        )

    def retrieve(self, frame_ids, inference_lock):
        if self.detector is None:
            with inference_lock:
                self.detector = SaladLoopDetector(
                    self.detector_config, self.frames, self.config["system"]["device"]
                )
        return self.detector.observe(frame_ids, inference_lock)

    def observe(self, window, candidates, snapshot):
        """Screen proposals against the geometry committed for this window."""
        selected = []
        for loop in self.selector.observe(window, candidates, snapshot.centers):
            sizes, intrinsics, rotations = [], [], []
            for context, frame in (
                (loop.local_chunk_a, loop.candidate.frame_a),
                (loop.local_chunk_b, loop.candidate.frame_b),
            ):
                size = tuple(self.store.load_window_metadata(context)["image_size"])
                intrinsic, pose = self.map_alignment.camera(
                    context, frame, snapshot.world[context]
                )
                intrinsic = np.diag([size[1], size[0], 1.0]) @ intrinsic
                intrinsic[:2, 2] -= 0.5
                sizes.append(size)
                intrinsics.append(intrinsic)
                rotations.append(pose[:3, :3])
            geometry = LoopGeometry(
                tuple(sizes),
                tuple(intrinsics),
                rotations[0].T @ rotations[1],
            )
            selected.append((loop, geometry))
        return tuple(selected)

    def close_detector(self):
        self.detector = None

    def verify(self, task):
        """Check retrieved images before preparing a joint reconstruction."""

        loop, geometry = task.window, task.geometry
        frames = (loop.candidate.frame_a, loop.candidate.frame_b)
        features = [
            self.image_features.get(
                frame, size, partial(load_gray_image, self.frames, frame, size)
            )
            for frame, size in zip(frames, geometry.image_sizes, strict=True)
        ]
        source, target = mutual_sift_matches(*features)
        rotation = relative_rotation_from_matches(source, target, *geometry.intrinsics)
        if rotation is None:
            return False
        cosine = (np.trace(geometry.relative_rotation.T @ rotation) - 1) / 2
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        return angle <= self.rotation_threshold_deg

    def infer(self, adapter, inference_lock, task) -> LoopResult | None:
        loop = task.window
        if self.selector.redundant(loop):
            return None
        if not self.verify(task):
            logger.info("LOOP | rejected id=%d by image geometry", loop.loop_id + 1)
            return None
        self.selector.accept(loop)
        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="loop-read"
        ) as reader:
            pending = reader.submit(
                self._load_observations, loop, task.trigger_local_chunk
            )
            prepared = adapter.prepare_input(
                range(len(loop.frame_ids)), 0, kind="loop", source_ids=loop.frame_ids
            )
            output = adapter.infer_context(prepared, inference_lock, task.weights)
            observations = pending.result()

        constraint = self._constraint_from_output(
            loop,
            output,
            published_window=task.trigger_local_chunk,
            observations=observations,
        )
        return LoopResult(loop, constraint)

    def _load_observations(self, loop, published_window):
        observations = LocalObservations(self.store)
        groups = (
            self._observation_pairs(loop, published_window)
            if self.depth_graph is not None
            else {
                loop.local_chunk_a: [(f, f) for f in loop.frame_ids_a],
                loop.local_chunk_b: [(f, f) for f in loop.frame_ids_b],
            }
        )
        for chunk_id, pairs in groups.items():
            frames = sorted({frame for _, frame in pairs})
            observations.load_field(chunk_id, "depth", frames)
            if self.use_scale_confidence or self.depth_graph is not None:
                observations.load_field(chunk_id, "depth_confidence", frames)
            if self.depth_graph is not None:
                observations.load_depth_layers(chunk_id, frames)
        return observations

    def commit(self, result):
        loop, constraint = result.window, result.constraint
        # These ratios condition loop depth on the aligned local scales.
        self.loop_scale_edges.extend(constraint.scale_edges)
        if constraint.depth_factors is not None:
            self.depth_graph.add_window(constraint.depth_factors)
        self.map_alignment.add_calibration(constraint.calibrated_window)
        self.constraints.append(
            PoseEdge(loop.local_chunk_a, loop.local_chunk_b, constraint.measurement)
        )

    def refine(self, initial):
        if not self.constraints:
            return initial
        graph = PoseGraph(
            initial,
            self.map_alignment.transforms,
            self.constraints,
            self.config["alignment"]["pose"],
        )
        logger.info(
            f"LOOP | optimizing group=sim3 windows={len(initial)} "
            f"loop_factors={len(self.constraints)}",
        )
        result = graph.optimize()
        logger.info(
            f"LOOP | optimized cost={result.cost_before:.3g}->"
            f"{result.cost_after:.3g} iterations={result.iterations} "
            f"converged={result.converged}",
        )
        return graph.poses

    def _constraint_from_output(
        self,
        loop_window: LoopContext,
        output,
        *,
        published_window: int,
        observations,
    ) -> LoopConstraint:
        actual_frame_ids = list(loop_window.frame_ids)
        side_size = len(loop_window.frame_ids_a)
        alignment_a, scale_a = self._align_side(
            loop_window.loop_id,
            loop_window.local_chunk_a,
            list(loop_window.frame_ids_a),
            list(range(side_size)),
            output,
            observations,
        )
        alignment_b, scale_b = self._align_side(
            loop_window.loop_id,
            loop_window.local_chunk_b,
            list(loop_window.frame_ids_b),
            list(range(side_size, len(actual_frame_ids))),
            output,
            observations,
        )
        # Both alignments map the joint reconstruction into local window coordinates.
        measurement_b_to_a = alignment_a.compose(alignment_b.inverse())
        factors = (
            self._depth_factors(
                loop_window,
                output,
                observations,
                published_window=published_window,
            )
            if self.depth_graph is not None
            else None
        )
        logger.info(
            f"LOOP | loop={loop_window.loop_id + 1} "
            f"windows={loop_window.local_chunk_a + 1}->"
            f"{loop_window.local_chunk_b + 1} frames={len(actual_frame_ids)} "
            f"scale={measurement_b_to_a.scale:.3g}",
        )
        return LoopConstraint(
            measurement_b_to_a,
            (scale_a, scale_b),
            factors,
            CalibratedChunk.from_output(
                ("loop", loop_window.loop_id),
                output,
                actual_frame_ids,
            )
            if self.config["alignment"]["calibration"]
            else None,
        )

    def _align_side(
        self,
        loop_id: int,
        local_chunk_id: int,
        actual_frame_ids: list[int],
        inference_ids: list[int],
        output,
        observations,
    ):
        def by_frame(values):
            return {
                f: values[i]
                for f, i in zip(actual_frame_ids, inference_ids, strict=True)
            }

        confidence = None
        if self.use_scale_confidence:
            confidence = (
                by_frame(output.depth_confidence),
                observations.load_field(
                    local_chunk_id, "depth_confidence", actual_frame_ids
                ),
            )
        scale_edge = relative_scale_edge(
            ("loop", loop_id),
            ("local", local_chunk_id),
            by_frame(output.depth),
            observations.load_field(local_chunk_id, "depth", actual_frame_ids),
            confidence=confidence,
            confidence_threshold_ratio=self.confidence_ratio,
        )
        relative_scale = float(np.exp(scale_edge.log_ratio))
        local_poses = self.store.load_field(
            local_chunk_id, "local_poses", actual_frame_ids
        )
        alignment = camera_registration(
            [output.local_poses[frame_id] for frame_id in inference_ids],
            [local_poses[frame_id] for frame_id in actual_frame_ids],
            relative_scale,
        )
        return alignment, scale_edge

    def _depth_factors(self, loop, output, observations, *, published_window):
        settings = self.config["alignment"]["depth"]
        split, count = len(loop.frame_ids_a), len(loop.frame_ids)
        # Temporal edges connect adjacent slots within each side of the loop.
        temporal_pairs = [
            pair
            for start, stop in ((0, split), (split, count))
            for pair in pairwise(range(start, stop))
        ]
        layers = build_regional_context(
            ("loop", loop.loop_id),
            output,
            settings,
            self.confidence_ratio,
            temporal_pairs=temporal_pairs,
        )
        layers.inter_edges = tuple(
            edge
            for chunk_id, pairs in sorted(
                self._observation_pairs(loop, published_window).items()
            )
            for edge in local_depth_edges(
                observations,
                chunk_id,
                layers,
                output,
                pairs,
                confidence_threshold_ratio=self.confidence_ratio,
            )
        )
        return layers.factors()

    def _observation_pairs(self, loop, published_window):
        grouped = {}
        for slot, frame in enumerate(loop.frame_ids):
            for chunk_id in self.observation_chunk_ids[frame]:
                if chunk_id <= published_window:
                    grouped.setdefault(chunk_id, []).append((slot, frame))
        return grouped

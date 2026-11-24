from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from vggt_long_plus_plus.chunks.local_chunk import LocalChunk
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
from vggt_long_plus_plus.geometry.scale_measurement import (
    get_scale_confidence_threshold_ratio,
)
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.depth_graph import RegionalDepthGraph
from vggt_long_plus_plus.graph.factor_graph import FactorGraph
from vggt_long_plus_plus.graph.scale_graph import ScaleEdge, relative_scale_edge
from vggt_long_plus_plus.reconstruction.image_matching import (
    load_gray_image,
    mutual_sift_matches,
    relative_rotation_from_matches,
)
from vggt_long_plus_plus.reconstruction.lora import (
    LoRASnapshot,
    inference_weight_context,
)

from .depth import LocalObservations, local_depth_edges
from .pose_graph import build_pose_graph, pose_optimizer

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
    lora_snapshot: LoRASnapshot | None = None


@dataclass(frozen=True)
class LoopResult:
    window: LoopContext
    constraint: LoopConstraint


class LoopAlignment:
    def __init__(
        self,
        config: dict,
        dataset,
        store,
        *,
        map_alignment,
        observation_chunk_ids,
        image_features,
        detector_type=SaladLoopDetector,
        depth_graph: RegionalDepthGraph | None = None,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.store = store
        self.detector_type = detector_type
        self.depth_graph = depth_graph
        self.depth_alignment_enabled = depth_graph is not None and config.get(
            "alignment", {}
        ).get("depth", {}).get("enabled", False)
        # Retrieval belongs to the publisher; constraints to the sole graph writer.
        self.detector = None
        self.constraints = []
        self.loop_scale_edges = []
        self.map_alignment = map_alignment
        self.observation_chunk_ids = observation_chunk_ids
        self.image_features = image_features
        detector_cfg = config.get("loop_chunk", {}).get("detector", {})
        self.selector = LoopSelector(detector_cfg)
        self.rotation_threshold_deg = float(
            detector_cfg.get("rotation_threshold_deg", 90.0)
        )

    def observe(self, window, frame_ids, inference_lock, snapshot):
        cfg = self.config["loop_chunk"]
        candidates = ()
        if frame_ids:
            if self.detector is None:
                self.detector = self.detector_type(
                    cfg,
                    self.dataset.image_paths_for(range(len(self.dataset))),
                )
            candidates = self.detector.observe(frame_ids, inference_lock)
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
        if self.detector is not None:
            self.detector.close()

    def verify(self, task):
        """Check retrieved images before preparing a joint reconstruction."""

        loop, geometry = task.window, task.geometry
        frames = (loop.candidate.frame_a, loop.candidate.frame_b)
        paths = self.dataset.image_paths_for(frames)
        features = []
        for frame, image_size, path in zip(
            frames, geometry.image_sizes, paths, strict=True
        ):
            features.append(
                self.image_features.get(
                    frame, image_size, lambda: load_gray_image(path, image_size)
                )
            )
        source, target = mutual_sift_matches(*features)
        rotation, _ = relative_rotation_from_matches(
            source, target, *geometry.intrinsics
        )
        angle = None
        if rotation is not None:
            angle = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            (np.trace(geometry.relative_rotation.T @ rotation) - 1) / 2,
                            -1,
                            1,
                        )
                    )
                )
            )
        return angle is not None and angle <= self.rotation_threshold_deg

    def infer(self, adapter, inference_lock, task) -> LoopResult | None:
        loop = task.window
        if not self.verify(task):
            logger.info(
                f"LOOP | rejected id={loop.loop_id} by image geometry",
            )
            return None
        if self.selector.redundant(loop):
            return None
        self.selector.accept(loop)
        # One task owns the read buffer. Historical observations arrive while
        # images are prepared and the joint forward uses the shared model.
        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="loop-read"
        ) as reader:
            pending = reader.submit(
                self._load_observations, loop, task.trigger_local_chunk
            )
            prepared = adapter.prepare_input(
                list(range(len(loop.frame_ids))),
                self.dataset.image_paths_for(loop.frame_ids),
                0,
            )

            with inference_lock:
                with inference_weight_context(
                    adapter,
                    use_adapted_weights=task.lora_snapshot is not None,
                    snapshot=task.lora_snapshot,
                ):
                    output = adapter.forward_prepared(prepared)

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
            if self.depth_alignment_enabled
            else {
                loop.local_chunk_a: [(f, f) for f in loop.frame_ids_a],
                loop.local_chunk_b: [(f, f) for f in loop.frame_ids_b],
            }
        )
        for chunk_id, pairs in groups.items():
            frames = sorted({frame for _, frame in pairs})
            for name in ("depth", "depth_confidence"):
                observations.load_field(chunk_id, name, frames)
            if self.depth_alignment_enabled:
                observations.load_depth_layers(chunk_id, frames)
        return observations

    def commit(self, result):
        loop, constraint = result.window, result.constraint
        # These ratios condition loop depth on the aligned local scales.
        self.loop_scale_edges.extend(constraint.scale_edges)
        if constraint.depth_factors is not None:
            self.depth_graph.add_window(constraint.depth_factors)
        self.map_alignment.add_calibration(constraint.calibrated_window)
        self.constraints.append((loop, constraint.measurement))

    def refine(self, initial_window_transforms):
        """Refine the current map with scale-aligned sequential and loop edges."""
        if not self.constraints:
            return initial_window_transforms
        alignment = self.map_alignment
        windows = alignment.windows[: len(initial_window_transforms)]
        graph = self._build_graph(
            windows,
            initial_window_transforms,
            alignment.transforms,
        )
        self._optimize(graph, len(windows))
        return {w: graph[("frame", w)] for w in initial_window_transforms}

    def _build_graph(
        self,
        windows: list[LocalChunk],
        initial_window_transforms: dict[int, Sim3],
        current_window_transforms: dict[int, Sim3],
    ) -> FactorGraph:
        initial = {w.chunk_id: initial_window_transforms[w.chunk_id] for w in windows}
        constraints = [
            (loop.local_chunk_a, loop.local_chunk_b, measurement)
            for loop, measurement in self.constraints
        ]
        return build_pose_graph(
            initial,
            current_window_transforms,
            constraints,
            self.config.get("alignment", {}).get("pose", {}),
        )

    def _optimize(self, graph: FactorGraph, window_count: int):
        optimizer_cfg = self.config.get("alignment", {}).get("pose", {})
        optimizer = pose_optimizer(optimizer_cfg)
        logger.info(
            f"LOOP | optimizing group=sim3 windows={window_count} "
            f"loop_factors={len(self.constraints)}",
        )

        result = optimizer.optimize(graph)
        logger.info(
            f"LOOP | optimized cost={result.cost_before:.3g}->"
            f"{result.cost_after:.3g} iterations={len(result.iterations)} "
            f"converged={result.converged}",
        )
        return result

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
        # Each alignment maps the common reconstruction into one local
        # window, so A o inv(B) maps window B into window A.
        measurement_b_to_a = alignment_a.compose(alignment_b.inverse())
        factors = (
            self._depth_factors(
                loop_window,
                output,
                observations,
                published_window=published_window,
            )
            if self.depth_alignment_enabled
            else None
        )
        logger.info(
            f"LOOP | loop={loop_window.loop_id + 1} "
            f"windows={loop_window.local_chunk_a}->"
            f"{loop_window.local_chunk_b} frames={len(actual_frame_ids)} "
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
            if self.config.get("alignment", {}).get("calibration", False)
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
        local_maps = observations.load_field(local_chunk_id, "depth", actual_frame_ids)
        loop_maps = output.depth
        loop_maps = {
            frame: loop_maps[inference]
            for frame, inference in zip(actual_frame_ids, inference_ids, strict=True)
        }
        local_depth_confidence = observations.load_field(
            local_chunk_id,
            "depth_confidence",
            actual_frame_ids,
        )
        loop_depth_confidence = {
            frame: output.depth_confidence[inference]
            for frame, inference in zip(actual_frame_ids, inference_ids, strict=True)
        }
        scale_edge = relative_scale_edge(
            ("loop", loop_id),
            ("local", local_chunk_id),
            loop_maps,
            local_maps,
            "loop_local",
            confidence=(loop_depth_confidence, local_depth_confidence),
            confidence_threshold_ratio=get_scale_confidence_threshold_ratio(
                self.config
            ),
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
        settings = self.config.get("alignment", {}).get("depth", {})
        confidence_ratio = get_scale_confidence_threshold_ratio(self.config)
        split, count = len(loop.frame_ids_a), len(loop.frame_ids)
        # Slots identify occurrences; temporal edges stay within each segment.
        temporal_pairs = [
            pair
            for start, stop in ((0, split), (split, count))
            for pair in pairwise(range(start, stop))
        ]
        layers = build_regional_context(
            ("loop", loop.loop_id),
            output,
            settings,
            confidence_ratio,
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
                confidence_threshold_ratio=confidence_ratio,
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

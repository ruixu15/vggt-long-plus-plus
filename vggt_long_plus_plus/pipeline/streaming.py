"""Stream local predictions to a serial graph writer and a bounded backend."""

from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import numpy as np

from vggt_long_plus_plus.alignment.loop import LoopResult, LoopTask
from vggt_long_plus_plus.alignment.scale_alignment import (
    KeyframeResult,
    KeyframeTask,
    ScaleGraphAlignment,
)
from vggt_long_plus_plus.chunks.keyframe_chunk import KeyframeChunk
from vggt_long_plus_plus.chunks.keyframes import KeyframeSelector
from vggt_long_plus_plus.chunks.local import LocalReconstructor
from vggt_long_plus_plus.chunks.local_chunk import group_frames_by_owner
from vggt_long_plus_plus.geometry.angular_parallax import (
    angular_parallax_score,
    camera_points_from_depth,
)
from vggt_long_plus_plus.geometry.scale_measurement import (
    get_scale_confidence_threshold_ratio,
)
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.reconstruction.online_adaptation import CameraGuidedAdaptation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _KeyframeGeometry:
    world_to_keyframe: Sim3
    points: np.ndarray
    point_norm_sq: np.ndarray


class StreamingPipeline:
    def __init__(
        self,
        config,
        backend: ScaleGraphAlignment,
        windows,
        owners,
        observation_chunk_ids,
        image_features,
    ):
        self.config = config
        self.backend = backend
        self.windows = windows
        self.owner_frames = group_frames_by_owner(owners)
        self.observation_chunk_ids = observation_chunk_ids
        self.image_features = image_features
        self.inference_lock = Lock()
        self.next_retrieval = None
        self.depth_confidence_threshold_ratio = get_scale_confidence_threshold_ratio(
            config
        )
        cfg = config["keyframe_chunk"]
        self.selector = KeyframeSelector(
            chunk_size=cfg["chunk_size"],
            overlap=cfg["chunk_overlap"],
            angular_parallax_threshold=cfg["angular_parallax_threshold"],
        )
        self.use_keyframe_weights = cfg["use_adapted_weights"]
        self.use_loop_weights = config["loop_chunk"]["use_adapted_weights"]
        self.keyframe_forwards = 0
        self.last_keyframe_geometry = None
        self.keyframe_weights = None
        self.pending_keyframes = deque()
        self.inflight = deque()

    def run(self, adapter):
        self.adapter = adapter
        adaptation = None
        if self.config["online_adaptation"]["enabled"]:
            adaptation = CameraGuidedAdaptation(
                adapter, self.config, image_features=self.image_features
            )
        local = LocalReconstructor(
            adapter, self.backend.store, self.config, self.inference_lock, adaptation
        )
        # The graph worker shuts down last to commit pending inference results.
        try:
            with (
                ThreadPoolExecutor(1, thread_name_prefix="graph") as self.graph,
                ThreadPoolExecutor(1, thread_name_prefix="alignment") as self.inference,
                ThreadPoolExecutor(1, thread_name_prefix="retrieval") as self.retrieval,
            ):
                local.run(self.windows, self._consume_local)
                self.selector.finalize()
                self._submit_completed_windows()
                while self.inflight:
                    self._finish_oldest()
        finally:
            self.backend.loop_backend.close_detector()
            self.image_features.clear()

    def _submit_backend(self, infer, *args):
        # Two tasks let inference overlap the preceding graph update.
        if len(self.inflight) == 2:
            self._finish_oldest()
        self.inflight.append(self.inference.submit(self._infer_backend, infer, *args))

    def _infer_backend(self, infer, *args):
        result = infer(self.adapter, self.inference_lock, *args)
        if result is not None:
            return self.graph.submit(self._commit_backend, result)

    def _finish_oldest(self):
        commit = self.inflight.popleft().result()
        if commit is not None:
            commit.result()

    def _commit_backend(self, result):
        if isinstance(result, KeyframeResult):
            self.backend.commit(result)
        elif isinstance(result, LoopResult):
            self.backend.loop_backend.commit(result)
            self.backend.optimize("loop")
        else:
            raise TypeError(f"Unknown context result: {type(result).__name__}")

    def _commit_local(self, window, scale, edge, factors, packet):
        self.backend.add_local_node(
            window.chunk_id, float(np.log(scale)), edge, factors
        )
        alignment = self.backend.map_alignment
        alignment.commit_local(window, packet, self.backend.scale_graph.local_scales)
        self.backend.streaming_mapper.submit(alignment.take_world_updates())
        logger.info(
            "GRAPH | local window=%d committed through frame %d",
            window.chunk_id + 1,
            window.end_exclusive - 1,
        )
        return alignment.snapshot()

    def _retrieve(self, index):
        start = self.windows[index - 1].end_exclusive if index else 0
        stop = self.windows[index].end_exclusive
        return self.retrieval.submit(
            self.backend.loop_backend.retrieve,
            list(range(start, stop)),
            self.inference_lock,
        )

    def _consume_local(
        self, window, output, transform, edge, layers, registration, weights
    ):
        # Retrieve one window ahead and screen each match against its own map revision.
        current = self.next_retrieval or self._retrieve(window.chunk_id)
        if window.chunk_id + 1 < len(self.windows):
            self.next_retrieval = self._retrieve(window.chunk_id + 1)
        self.published_local_window = window.chunk_id
        self.keyframe_weights = weights if self.use_keyframe_weights else None
        packet = self.backend.map_alignment.prepare_local(window, output, registration)
        factors = layers.factors() if layers is not None else None
        snapshot = self.graph.submit(
            self._commit_local, window, transform.scale, edge, factors, packet
        ).result()
        self._select_keyframes(window, output, transform)
        loops = self.backend.loop_backend
        for loop, geometry in loops.observe(window, current.result(), snapshot):
            task = LoopTask(
                loop,
                window.chunk_id,
                geometry,
                weights if self.use_loop_weights else None,
            )
            self._submit_backend(loops.infer, task)

    def _submit_completed_windows(self):
        for ids in self.selector.pop_completed_window_frame_ids():
            window = KeyframeChunk(
                self.keyframe_forwards, ids, ids[(len(ids) - 1) // 2]
            )
            self.keyframe_forwards += 1
            # A keyframe window needs all local observations of its frames.
            ready = max(max(self.observation_chunk_ids[f]) for f in ids)
            self.pending_keyframes.append(
                (ready, KeyframeTask(window, self.keyframe_weights))
            )
        while (
            self.pending_keyframes
            and self.pending_keyframes[0][0] <= self.published_local_window
        ):
            _, task = self.pending_keyframes.popleft()
            self._submit_backend(self.backend.infer, task, self.observation_chunk_ids)

    def _select_keyframes(self, window, output, window_transform):
        for frame_id in self.owner_frames[window.chunk_id]:
            pose = window_transform.compose(
                Sim3.from_matrix(output.local_poses[frame_id])
            )
            if self.last_keyframe_geometry is None:
                score = 0.0
            else:
                candidate_center = (
                    self.last_keyframe_geometry.world_to_keyframe.transform(
                        pose.translation
                    )
                )
                score = angular_parallax_score(
                    self.last_keyframe_geometry.points,
                    self.last_keyframe_geometry.point_norm_sq,
                    candidate_center,
                )
            if self.selector.select(frame_id, score):
                points = camera_points_from_depth(
                    output.depth[frame_id],
                    output.intrinsics[frame_id],
                    output.depth_confidence[frame_id],
                    confidence_threshold_ratio=self.depth_confidence_threshold_ratio,
                )
                self.last_keyframe_geometry = _KeyframeGeometry(
                    pose.inverse(),
                    points,
                    np.einsum("ij,ij->i", points, points),
                )
        self._submit_completed_windows()

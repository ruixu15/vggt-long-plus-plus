from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from queue import Queue
from threading import Lock

import numpy as np

from vggt_long_plus_plus.alignment.geometry import MapWindow
from vggt_long_plus_plus.alignment.loop import LoopResult, LoopTask
from vggt_long_plus_plus.alignment.scale_alignment import (
    KeyframeResult,
    KeyframeTask,
    ScaleGraphAlignment,
)
from vggt_long_plus_plus.chunks.keyframe_chunk import KeyframeChunk
from vggt_long_plus_plus.chunks.keyframes import KeyframeSelector
from vggt_long_plus_plus.chunks.local import LocalReconstructor
from vggt_long_plus_plus.chunks.local_chunk import (
    LocalChunk,
    group_frames_by_owner,
)
from vggt_long_plus_plus.geometry.angular_parallax import (
    angular_parallax_score,
    camera_points_from_depth,
)
from vggt_long_plus_plus.geometry.depth_alignment import RegionFactors
from vggt_long_plus_plus.geometry.scale_measurement import (
    get_scale_confidence_threshold_ratio,
)
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.scale_graph import ScaleEdge
from vggt_long_plus_plus.reconstruction.online_adaptation import CameraGuidedAdaptation

logger = logging.getLogger(__name__)


_GRAPH_STOP = object()


@dataclass(frozen=True)
class _LocalGraphEvent:
    window: LocalChunk
    window_transform: Sim3
    scale_edge: ScaleEdge | None
    depth_factors: RegionFactors | None = None
    map_window: MapWindow | None = None
    committed: Future | None = None


@dataclass(frozen=True)
class _BackendGraphEvent:
    result: KeyframeResult | LoopResult
    committed: Future


@dataclass(frozen=True)
class _KeyframeGeometry:
    world_to_keyframe: Sim3
    points: np.ndarray
    point_norm_sq: np.ndarray


class StreamingPipeline:
    def __init__(
        self,
        config: dict,
        dataset,
        store,
        keyframe_backend: ScaleGraphAlignment,
        windows: list[LocalChunk],
        owners: dict[int, int],
        *,
        observation_chunk_ids,
        image_features,
        map_alignment=None,
        loop_backend=None,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.store = store
        self.keyframe_backend = keyframe_backend
        self.windows = windows
        self.owners = owners
        self.owner_frames = group_frames_by_owner(owners)
        self.observation_chunk_ids = observation_chunk_ids
        self.image_features = image_features
        self.map_alignment = map_alignment
        self.loop_backend = loop_backend
        self.retrieved_frames = 0
        self.depth_confidence_threshold_ratio = get_scale_confidence_threshold_ratio(
            config
        )
        self.selector = self._create_selector()
        self.keyframe_forwards = 0
        self.last_keyframe_geometry: _KeyframeGeometry | None = None

    def _create_selector(self) -> KeyframeSelector | None:
        keyframe_cfg = self.config["keyframe_chunk"]
        selector = KeyframeSelector(
            chunk_size=int(keyframe_cfg["chunk_size"]),
            overlap=int(keyframe_cfg["chunk_overlap"]),
            angular_parallax_threshold=float(
                keyframe_cfg.get("angular_parallax_threshold", 0.01)
            ),
        )
        return selector

    def run(self, adapter) -> None:
        self.adapter = adapter
        self.inference_lock = Lock()
        update_config = self.config.get("online_adaptation", {})
        self.online_adaptation_enabled = bool(update_config.get("enabled", False))
        self.self_tuner = (
            CameraGuidedAdaptation(
                adapter, self.config, image_features=self.image_features
            )
            if self.online_adaptation_enabled
            else None
        )
        self.lora_state = self.self_tuner.lora_state if self.self_tuner else None
        self.graph_queue: Queue = Queue()
        self.graph_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="graph"
        )
        self.backend_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="alignment-inference"
        )
        self.backend_futures = deque()
        self.pending_keyframe_tasks: deque[tuple[int, KeyframeTask]] = deque()
        self.published_local_window = -1
        self.graph_future = self.graph_executor.submit(self._graph_worker)
        logger.info(
            "GRAPH | online worker started",
        )

        try:
            self.local_reconstructor = LocalReconstructor(
                adapter,
                self.store,
                self.config,
                inference_lock=self.inference_lock,
                require_depth_layers=(self.keyframe_backend.depth_graph is not None),
                map_alignment=self.map_alignment,
                self_tuner=self.self_tuner,
                snapshot_weights=(
                    self.lora_state.snapshot if self.lora_state is not None else None
                ),
            )
            self.local_reconstructor.run(self.windows, self._consume_local)
            if self.selector is not None:
                self.selector.finalize()
                self._submit_completed_windows()
        finally:
            # Producers finish before the stop event, even if inference failed.
            try:
                if self.backend_executor is not None:
                    self.backend_executor.shutdown(wait=True)
            finally:
                self.graph_queue.put(_GRAPH_STOP)
                self.graph_executor.shutdown(wait=True)
                if self.loop_backend is not None:
                    self.loop_backend.close_detector()
                self.image_features.clear()

        self.graph_future.result()
        for future in self.backend_futures:
            future.result()

    def _submit_completed_windows(self) -> None:
        for frame_ids in self.selector.pop_completed_window_frame_ids():
            self._submit_keyframe(
                KeyframeChunk(
                    self.keyframe_forwards,
                    frame_ids,
                    frame_ids[(len(frame_ids) - 1) // 2],
                )
            )

    def _submit_keyframe(self, short_window: KeyframeChunk) -> None:
        snapshot = None
        if self.lora_state is not None and self.config["keyframe_chunk"].get(
            "use_adapted_weights", True
        ):
            snapshot = self.local_reconstructor.published_weights
        task = KeyframeTask(short_window, snapshot)
        self.keyframe_forwards += 1
        ready_window = max(
            max(self.observation_chunk_ids[frame_id])
            for frame_id in task.window.selected_frame_ids
        )
        self.pending_keyframe_tasks.append((ready_window, task))
        self._dispatch_ready_keyframe()

    def _dispatch_ready_keyframe(self) -> None:
        if self.backend_executor is None:
            return
        while (
            self.pending_keyframe_tasks
            and self.pending_keyframe_tasks[0][0] <= self.published_local_window
        ):
            _, task = self.pending_keyframe_tasks.popleft()
            self._submit_backend(
                self.keyframe_backend.infer,
                task,
                self.observation_chunk_ids,
            )

    def _submit_backend(self, infer, *args, **kwargs):
        self._check_workers()
        # Two slots overlap inference with graph integration. A slot is released
        # when its measurements have updated the graph, not when inference ends.
        if len(self.backend_futures) == 2:
            self._await_graph(self.backend_futures.popleft())
        committed = Future()
        self.backend_futures.append(committed)
        self.backend_executor.submit(
            self._infer_backend, committed, infer, args, kwargs
        )

    def _infer_backend(self, committed, infer, args, kwargs):
        try:
            result = infer(self.adapter, self.inference_lock, *args, **kwargs)
            if result is None:
                committed.set_result(None)
            else:
                self.graph_queue.put(_BackendGraphEvent(result, committed))
        except BaseException as error:
            committed.set_exception(error)

    def _await_graph(self, committed):
        wait((committed, self.graph_future), return_when=FIRST_COMPLETED)
        if self.graph_future.done():
            self.graph_future.result()
        return committed.result()

    def _check_workers(self) -> None:
        if self.graph_future.done():
            self.graph_future.result()
        while self.backend_futures and self.backend_futures[0].done():
            self.backend_futures.popleft().result()

    def _submit_loops(self, loops):
        snapshot = None
        if (
            loops
            and self.lora_state is not None
            and self.config["loop_chunk"].get("use_adapted_weights", True)
        ):
            snapshot = self.local_reconstructor.published_weights
        for loop, geometry in loops:
            task = LoopTask(
                loop,
                self.published_local_window,
                geometry,
                snapshot,
            )
            self._submit_backend(self.loop_backend.infer, task)

    def _consume_local(
        self,
        window: LocalChunk,
        output,
        window_transform: Sim3,
        scale_edge: ScaleEdge | None,
        depth_alignment=None,
        map_window=None,
    ) -> None:
        self._check_workers()
        self.published_local_window = window.chunk_id
        committed = Future() if (self.loop_backend is not None) else None
        self.graph_queue.put(
            _LocalGraphEvent(
                window,
                window_transform,
                scale_edge,
                depth_factors=(
                    depth_alignment.factors()
                    if depth_alignment is not None
                    and self.keyframe_backend.depth_graph is not None
                    else None
                ),
                map_window=map_window,
                committed=committed,
            )
        )
        snapshot = None
        if committed is not None:
            snapshot = self._await_graph(committed)
            self._check_workers()
        if self.selector is not None:
            self._select_keyframes(window, output, window_transform)
        self._dispatch_ready_keyframe()
        if self.loop_backend is not None:
            frame_ids = list(range(self.retrieved_frames, window.end_exclusive))
            self.retrieved_frames = window.end_exclusive
            self._submit_loops(
                self.loop_backend.observe(
                    window,
                    frame_ids,
                    self.inference_lock,
                    snapshot,
                )
            )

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

    def _graph_worker(self) -> None:
        while True:
            event = self.graph_queue.get()
            if event is _GRAPH_STOP:
                return
            if not isinstance(event, (_LocalGraphEvent, _BackendGraphEvent)):
                raise TypeError(f"Unknown online graph event: {type(event).__name__}")
            try:
                snapshot = None
                if isinstance(event, _LocalGraphEvent):
                    self.keyframe_backend.add_local_node(
                        event.window.chunk_id,
                        float(np.log(event.window_transform.scale)),
                        event.scale_edge,
                        event.depth_factors,
                    )
                    if self.map_alignment is not None:
                        self.map_alignment.commit_local(
                            event.window,
                            event.map_window,
                            self.keyframe_backend.scale_graph.local_scales,
                        )
                        if self.keyframe_backend.streaming_mapper is not None:
                            self.keyframe_backend.streaming_mapper.submit(
                                self.map_alignment.take_world_updates()
                            )
                    logger.info(
                        f"GRAPH | local window={event.window.chunk_id + 1} "
                        f"committed through frame {event.window.end_exclusive - 1}",
                    )
                    if self.loop_backend is not None:
                        snapshot = self.map_alignment.snapshot()
                elif isinstance(event.result, KeyframeResult):
                    self.keyframe_backend.commit(event.result)
                elif isinstance(event.result, LoopResult):
                    self.loop_backend.commit(event.result)
                    self.keyframe_backend.optimize("loop")
                else:
                    raise TypeError(
                        f"Unknown context result: {type(event.result).__name__}"
                    )
            except BaseException as error:
                if event.committed is not None:
                    event.committed.set_exception(error)
                raise
            else:
                if event.committed is not None:
                    event.committed.set_result(snapshot)

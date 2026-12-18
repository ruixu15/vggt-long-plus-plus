"""Streaming monocular reconstruction."""

import os
import random
from pathlib import Path

import numpy as np
import torch

from vggt_long_plus_plus.adapters import ADAPTERS
from vggt_long_plus_plus.alignment.geometry import GeometryAlignment
from vggt_long_plus_plus.alignment.loop import LoopAlignment
from vggt_long_plus_plus.alignment.scale_alignment import ScaleGraphAlignment
from vggt_long_plus_plus.chunks.keyframe import KeyframeSelector
from vggt_long_plus_plus.chunks.local import (
    build_local_chunks,
    index_window_observations,
)
from vggt_long_plus_plus.geometry.matching import SiftFeatureCache
from vggt_long_plus_plus.graph.depth_graph import RegionalDepthGraph
from vggt_long_plus_plus.graph.scale_graph import ScaleFactorGraph
from vggt_long_plus_plus.pipeline.artifacts import RunArtifacts
from vggt_long_plus_plus.pipeline.frames import FrameReader
from vggt_long_plus_plus.pipeline.streaming import StreamingPipeline
from vggt_long_plus_plus.pipeline.streaming_mapper import StreamingMapper
from vggt_long_plus_plus.storage.predictions import PredictionStore


def configure_numerics():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.set_float32_matmul_precision("highest")


def reconstruct(dataset, config, output):
    """Reconstruct an ordered RGB sequence in a new output directory."""
    adapter_type = ADAPTERS[config["model"]["backbone"]]
    configure_numerics()
    seed = config["system"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    output = Path(output)
    with FrameReader(dataset) as frames:
        _run(frames, adapter_type, config, output, seed)
    return output


def _run(frames, adapter_type, config, output, seed):
    dataset = frames.dataset
    local = config["local_chunk"]
    windows = build_local_chunks(
        len(dataset), local["chunk_size"], local["chunk_overlap"]
    )
    keyframes = config["keyframe_chunk"]
    selector = KeyframeSelector(
        chunk_size=keyframes["chunk_size"],
        overlap=keyframes["chunk_overlap"],
        angular_parallax_threshold=keyframes["angular_parallax_threshold"],
    )
    output.mkdir(parents=True)
    store = PredictionStore(output / "local")
    fit = config["alignment"]["scale"]
    scales = ScaleFactorGraph(
        fit["huber_delta"],
        fit["max_iterations"],
        fit["convergence_tolerance"],
        linear_solver=fit["linear_solver"],
        prior_weight=fit["prior_weight"],
    )
    alignment = GeometryAlignment(windows, config)
    observations = index_window_observations(len(dataset), windows)
    image_features = SiftFeatureCache()
    depth_graph = (
        RegionalDepthGraph() if config["alignment"]["depth"]["enabled"] else None
    )
    loops = LoopAlignment(
        config,
        frames,
        store,
        map_alignment=alignment,
        observation_chunk_ids=observations,
        image_features=image_features,
        depth_graph=depth_graph,
    )
    adapter = adapter_type(config, frames)
    artifacts = RunArtifacts(config, frames, store, output, np.random.default_rng(seed))
    with StreamingMapper(artifacts, windows) as mapper:
        scales_backend = ScaleGraphAlignment(
            config,
            store,
            scales,
            depth_graph=depth_graph,
            map_alignment=alignment,
            loop_backend=loops,
            streaming_mapper=mapper,
        )
        pipeline = StreamingPipeline(
            config, scales_backend, windows, observations, image_features, selector
        )
        pipeline.run(adapter)
        scales_backend.optimize("final")
    alignment.publish(dataset.sequence, output)
    artifacts.write_dense_map()

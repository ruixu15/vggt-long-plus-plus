"""Streaming monocular reconstruction."""

import random
from pathlib import Path

import numpy as np
import torch

from vggt_long_plus_plus.alignment.geometry import GeometryAlignment
from vggt_long_plus_plus.alignment.loop import LoopAlignment
from vggt_long_plus_plus.alignment.scale_alignment import ScaleGraphAlignment
from vggt_long_plus_plus.chunks.local_chunk import (
    build_local_chunks,
    index_window_observations,
)
from vggt_long_plus_plus.chunks.ownership import assign_canonical_owners
from vggt_long_plus_plus.graph.depth_graph import RegionalDepthGraph
from vggt_long_plus_plus.graph.scale_graph import ScaleFactorGraph
from vggt_long_plus_plus.pipeline.artifacts import RunArtifacts
from vggt_long_plus_plus.pipeline.streaming import StreamingPipeline
from vggt_long_plus_plus.pipeline.streaming_mapper import StreamingMapper
from vggt_long_plus_plus.reconstruction.image_matching import SiftFeatureCache
from vggt_long_plus_plus.reconstruction.numerics import configure_numerics
from vggt_long_plus_plus.reconstruction.pi3_adapter import Pi3Adapter
from vggt_long_plus_plus.storage.predictions import PredictionStore


def reconstruct(dataset, config, output):
    """Reconstruct an ordered RGB sequence in a new output directory."""
    configure_numerics()
    seed = config["system"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    output = Path(output)
    output.mkdir(parents=True)
    store = PredictionStore(output / "local")
    settings = config["local_chunk"]
    windows = build_local_chunks(
        len(dataset),
        settings["chunk_size"],
        settings["chunk_overlap"],
        keep_full_size=True,
    )
    owners = assign_canonical_owners(len(dataset), windows)
    fit = config["alignment"]["scale"]
    scales = ScaleFactorGraph(
        fit["huber_delta"],
        fit["max_iterations"],
        fit["convergence_tolerance"],
        linear_solver=fit["linear_solver"],
        metric_prior_weight=fit.get("metric_prior_weight", 0.0),
    )
    alignment = GeometryAlignment(windows, owners, config)
    observations = index_window_observations(len(dataset), windows)
    image_features = SiftFeatureCache()
    depth_graph = (
        RegionalDepthGraph() if config["alignment"]["depth"]["enabled"] else None
    )
    loops = LoopAlignment(
        config,
        dataset,
        store,
        map_alignment=alignment,
        observation_chunk_ids=observations,
        image_features=image_features,
        depth_graph=depth_graph,
    )
    backbone = str(config["model"].get("backbone", "pi3")).lower()
    if backbone == "pi3":
        model = Pi3Adapter(config, dataset)
    elif backbone == "pi4":
        from vggt_long_plus_plus.reconstruction.pi4_adapter import Pi4Adapter

        model = Pi4Adapter(config, dataset)
    else:
        raise ValueError(f"Unknown model.backbone: {backbone}")
    artifacts = RunArtifacts(
        config, dataset, store, output, np.random.default_rng(seed)
    )
    with StreamingMapper(artifacts, windows, owners, depth_graph) as mapper:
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
            config,
            dataset,
            store,
            scales_backend,
            windows,
            owners,
            observation_chunk_ids=observations,
            map_alignment=alignment,
            loop_backend=loops,
            image_features=image_features,
        )
        pipeline.run(model)
        scales_backend.optimize("final")
    alignment.publish(dataset.sequence, output)
    artifacts.write_dense_map()
    return output

"""Sim(3) pose graphs for sequential and loop constraints."""

from __future__ import annotations

from itertools import pairwise

from vggt_long_plus_plus.graph.factor_graph import FactorGraph
from vggt_long_plus_plus.graph.factors import LocalPoseFactor, LoopFactor
from vggt_long_plus_plus.graph.lm_optimizer import LMOptimizer
from vggt_long_plus_plus.graph.nodes import FrameNode


def build_pose_graph(initial, current, constraints, config):
    """Express the current poses in the scale of the updated local chain."""
    graph = FactorGraph()
    ids = sorted(initial)
    anchor = ids[0]
    scale_ratio = initial[anchor].scale / current[anchor].scale
    for chunk_id in ids:
        pose = current[chunk_id].rescaled(scale_ratio)
        graph.add_frame(FrameNode(chunk_id, pose, fixed=chunk_id == anchor))
    for first, second in pairwise(ids):
        graph.add_factor(
            LocalPoseFactor(
                float(config.get("sequential_weight", 1.0)),
                first,
                second,
                initial[first].inverse().compose(initial[second]),
            )
        )
    for first, second, measurement in constraints:
        graph.add_factor(
            LoopFactor(
                float(config.get("loop_weight", 1.0)),
                first,
                second,
                measurement,
            )
        )
    return graph


def pose_optimizer(config):
    return LMOptimizer(
        max_iterations=int(config.get("max_iterations", 30)),
        lambda_initial=float(config.get("lambda_initial", 1.0e-6)),
        huber_delta=float(config.get("huber_delta", 1.0)),
        linear_solver=str(config.get("linear_solver", "normal_equations")),
        relative_cost_tolerance=float(config.get("relative_cost_tolerance", 1.0e-6)),
    )

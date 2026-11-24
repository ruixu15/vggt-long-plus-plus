"""Sim(3) pose graphs shared by streaming alignment and measurement replay."""

from __future__ import annotations

from vggt_long_plus_plus.graph.factor_graph import FactorGraph
from vggt_long_plus_plus.graph.factors import LocalPoseFactor, LoopFactor
from vggt_long_plus_plus.graph.lm_optimizer import LMOptimizer
from vggt_long_plus_plus.graph.nodes import FrameNode


def build_pose_graph(initial, current, constraints, config):
    """Use local-chain measurements with an independently initialized pose state."""
    graph = FactorGraph()
    ids = sorted(initial)
    for chunk_id in ids:
        graph.add_frame(
            FrameNode(chunk_id, current[chunk_id], fixed=chunk_id == ids[0])
        )
    for first, second in zip(ids[:-1], ids[1:], strict=True):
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

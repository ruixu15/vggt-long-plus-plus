import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt_long_plus_plus.graph.scale_graph import ScaleEdge, ScaleFactorGraph  # noqa: E402


def solve_chain(weight, ratios):
    graph = ScaleFactorGraph(0.1, 30, 1e-12, metric_prior_weight=weight)
    graph.add_local_node(0)
    for i, ratio in enumerate(ratios, start=1):
        edge = ScaleEdge(("local", i), ("local", i - 1), ratio, (), "local_local")
        graph.add_local_node(i, edge=edge)
    graph.optimize()
    return np.array([graph.local_scales[i] for i in range(len(ratios) + 1)])


def test_scale_prior():
    # Noisy relative scales of a chain whose windows are all metric (x = 0).
    ratios = np.random.default_rng(0).normal(0.0, 0.05, 50)
    free = solve_chain(0.0, ratios)
    assert np.allclose(free, np.r_[0, np.cumsum(ratios)], atol=1e-9)
    assert np.abs(solve_chain(1.0, ratios)).max() < np.abs(free).max()
    assert np.abs(solve_chain(100.0, ratios)).max() < 0.02

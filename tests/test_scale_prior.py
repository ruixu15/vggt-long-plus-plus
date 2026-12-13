"""Window scale priors and camera alignment."""

import unittest

import numpy as np
from scipy.special import huber

from vggt_long_plus_plus.alignment.pose_graph import build_pose_graph
from vggt_long_plus_plus.chunks.local_chunk import build_local_chunks
from vggt_long_plus_plus.chunks.trajectory import scaled_window_transforms
from vggt_long_plus_plus.config import CONFIG_DIR, load_config
from vggt_long_plus_plus.geometry.sim3 import Sim3
from vggt_long_plus_plus.graph.scale_graph import ScaleEdge, ScaleFactorGraph

ROOT = ("local", 0)
LOCAL = ("local", 1)
KEYFRAME = ("keyframe", 0)
DELTA = 0.1
PRIOR = 1 / 3


def measurement(target, d):
    return ScaleEdge(ROOT, target, d, (), f"local_{target[0]}")


def graph(d, *, weight=PRIOR, solver="normal_equations"):
    g = ScaleFactorGraph(
        DELTA,
        prior_weight=weight,
        linear_solver=solver,
        convergence_tolerance=1.0e-12,
    )
    g.add_local_node(0)
    g.add_local_node(1, edge=measurement(LOCAL, d))
    g.add_keyframe_node(0, (measurement(KEYFRAME, d),))
    return g


class ScalePriorTest(unittest.TestCase):
    def test_small_correction(self):
        d = 0.06
        g = graph(d)
        g.optimize()
        x = -d / (3 + PRIOR)
        self.assertAlmostEqual(g.values[ROOT], -2 * x)
        self.assertAlmostEqual(g.values[LOCAL], x)
        self.assertAlmostEqual(g.values[KEYFRAME], x)

    def test_large_correction_both_signs_and_solvers(self):
        for solver in ("lsmr", "normal_equations"):
            for d in (0.35, -0.35):
                with self.subTest(d=d, solver=solver):
                    g = graph(d, solver=solver)
                    result = g.optimize()
                    x = -np.sign(d) * DELTA / 2
                    root = d + (1 + PRIOR) * x
                    self.assertAlmostEqual(g.values[ROOT], root, places=9)
                    self.assertAlmostEqual(g.values[LOCAL], x, places=9)
                    self.assertAlmostEqual(g.values[KEYFRAME], x, places=9)
                    expected = (root - x - d) ** 2 + PRIOR * (
                        huber(DELTA, root) + 2 * huber(DELTA, x)
                    )
                    self.assertAlmostEqual(result.cost_after, expected, places=12)
                    self.assertLess(result.cost_after, result.cost_before)
                    self.assertTrue(result.converged)

    def test_zero_weight(self):
        for solver in ("normal_equations", "lsmr"):
            g = graph(0.35, weight=0.0, solver=solver)
            g.optimize()
            self.assertEqual(g.values[ROOT], 0.0)
            self.assertAlmostEqual(g.values[LOCAL], -0.35)
            self.assertAlmostEqual(g.values[KEYFRAME], -0.35)

    def test_conditioned_auxiliary_nodes(self):
        loop = ("loop", 0)
        aux = (measurement(loop, 0.35),)
        x = graph(0.35).conditioned_scales({0: 0.1, 1: 0.4}, aux)
        self.assertEqual(x[ROOT], 0.1)
        self.assertEqual(x[LOCAL], 0.4)
        self.assertAlmostEqual(x[loop], 0.1 - 0.35 + PRIOR * DELTA)
        self.assertAlmostEqual(x[KEYFRAME], x[loop])

    def test_disconnected_window(self):
        for weight in (0.0, PRIOR):
            with self.subTest(weight=weight):
                g = graph(0.06, weight=weight)
                g.add_local_node(2, log_scale=0.25)
                g.optimize()
                scales = g.aligned_scales()
                self.assertEqual(scales.keys(), g.gauge_component())
                if weight:
                    self.assertAlmostEqual(scales["local", 2], 0.0)
                else:
                    self.assertNotIn(("local", 2), scales)

    def test_model_priors(self):
        pi4 = load_config("kitti", CONFIG_DIR / "models/pi4.yaml")
        self.assertEqual(pi4["alignment"]["scale"]["prior_weight"], PRIOR)
        self.assertEqual(
            load_config("kitti")["alignment"]["scale"]["prior_weight"], 0.0
        )


class WindowAlignmentTest(unittest.TestCase):
    def test_first_camera_and_window_scales(self):
        windows = build_local_chunks(3, 2, 1)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        first = Sim3(1.0, rotation, [2, 1, 0])
        shared = Sim3(1.0, rotation, [2, 2, 0])
        poses = [{0: first.matrix, 1: shared.matrix}, {1: np.eye(4)}]
        transforms = scaled_window_transforms(
            windows, np.log([2, 3]), lambda w, _: poses[w]
        )
        origin = transforms[0].compose(first)
        np.testing.assert_allclose(origin.matrix, np.diag([2, 2, 2, 1]))
        self.assertAlmostEqual(transforms[1].scale, 3)
        np.testing.assert_allclose(transforms[1].translation, [2, 0, 0])

    def test_pose_graph_keeps_relative_warm_start(self):
        old = {0: Sim3.identity(), 1: Sim3(1.5, np.eye(3), [1, 2, 3])}
        new = {0: Sim3(2.0, np.eye(3), np.zeros(3)), 1: Sim3.identity()}
        poses = build_pose_graph(new, old, [], {})
        self.assertTrue(poses.frame_nodes[0].fixed)
        root = poses[("frame", 0)]
        self.assertAlmostEqual(root.scale, 2)
        relative = root.inverse().compose(poses[("frame", 1)])
        np.testing.assert_allclose(relative.matrix, old[1].matrix)

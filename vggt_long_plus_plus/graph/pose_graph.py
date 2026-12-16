"""Robust Sim(3) alignment of local windows and loop closures."""

from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, eye
from scipy.sparse.linalg import lsmr, spsolve
from scipy.special import huber

from vggt_long_plus_plus.geometry.sim3 import Sim3, matrix_exp_integral, skew

from . import OptimizationResult


@dataclass(frozen=True)
class PoseEdge:
    source: int
    target: int
    measurement: Sim3

    @cached_property
    def inverse(self):
        return self.measurement.inverse()

    @cached_property
    def adjoint(self):
        transform = self.inverse
        result = np.zeros((7, 7))
        result[:3, :3] = transform.rotation
        result[3:6, :3] = skew(transform.translation) @ transform.rotation
        result[3:6, 3:6] = transform.scale * transform.rotation
        result[3:6, 6] = -transform.translation
        result[6, 6] = 1.0
        return result

    def residual(self, poses):
        predicted = poses[self.source].inverse().compose(poses[self.target])
        return self.inverse.compose(predicted).log()

    def jacobians(self, residual):
        omega = skew(residual[:3])
        translation = residual[3:6]
        ad = np.zeros((7, 7))
        ad[:3, :3] = omega
        ad[3:6, :3] = skew(translation)
        ad[3:6, 3:6] = omega + residual[6] * np.eye(3)
        ad[3:6, 6] = -translation
        # J_r^-1(-x) = J_r^-1(x) - ad_x.
        target = np.linalg.solve(matrix_exp_integral(-ad), np.eye(7))
        source = -((target - ad) @ self.adjoint)
        return source, target


@dataclass(frozen=True)
class _Linearization:
    jacobian: csr_matrix
    residual: np.ndarray

    @cached_property
    def gradient(self):
        return self.jacobian.T @ self.residual

    @cached_property
    def normal(self):
        return (self.jacobian.T @ self.jacobian).tocsc()

    def step(self, damping, solver):
        size = self.jacobian.shape[1]
        if solver == "normal_equations":
            return spsolve(
                self.normal + damping * eye(size, format="csc"), -self.gradient
            )
        return lsmr(
            self.jacobian,
            -self.residual,
            damp=np.sqrt(damping),
            atol=1e-10,
            btol=1e-10,
            maxiter=max(100, 2 * size),
        )[0]


class PoseGraph:
    def __init__(self, initial, current, loops, config):
        self.config = config
        ids = sorted(initial)
        anchor = ids[0]
        ratio = initial[anchor].scale / current[anchor].scale
        self.poses = {i: current[i].rescaled(ratio) for i in ids}
        self.variables = ids[1:]
        self.edges = [
            PoseEdge(i, j, initial[i].inverse().compose(initial[j]))
            for i, j in pairwise(ids)
        ]
        self.edges.extend(loops)
        self.weights = np.repeat(
            [config["sequential_weight"], config["loop_weight"]],
            [len(self.variables), len(loops)],
        )
        index = {key: i for i, key in enumerate(ids)}
        self.columns = np.array(
            [index[k] for e in self.edges for k in (e.source, e.target)]
        )
        self.indptr = 2 * np.arange(len(self.edges) + 1)

    def _evaluate(self, poses):
        residuals = np.array([e.residual(poses) for e in self.edges])
        norms = np.linalg.norm(residuals, axis=1)
        delta = self.config["huber_delta"]
        cost = float(self.weights @ huber(delta, norms))
        scales = np.sqrt(self.weights / np.maximum(1.0, norms / delta))
        return cost, residuals, scales

    def _linearize(self, residuals, scales):
        blocks = np.array(
            [e.jacobians(r) for e, r in zip(self.edges, residuals, strict=True)]
        )
        blocks *= scales[:, None, None, None]
        # Omit the first pose's seven columns to fix the Sim(3) gauge.
        jacobian = bsr_matrix(
            (blocks.reshape(-1, 7, 7), self.columns, self.indptr),
            shape=(7 * len(self.edges), 7 * len(self.poses)),
        ).tocsr()[:, 7:]
        jacobian.eliminate_zeros()
        return _Linearization(jacobian, (scales[:, None] * residuals).ravel())

    def optimize(self):
        if not self.variables:
            return OptimizationResult(0.0, 0.0, 0, True)
        config = self.config
        damping = config["lambda_initial"]
        cost, residuals, scales = self._evaluate(self.poses)
        initial = cost
        system = None
        iterations = 0
        converged = False
        for _ in range(config["max_iterations"]):
            if system is None:
                system = self._linearize(residuals, scales)
                if np.linalg.norm(system.gradient, ord=np.inf) <= 1e-10:
                    converged = True
                    break
            step = system.step(damping, config["linear_solver"])
            if np.linalg.norm(step) < 1e-10:
                converged = True
                break
            iterations += 1
            candidate = self.poses.copy()
            for key, delta in zip(self.variables, step.reshape(-1, 7), strict=True):
                candidate[key] = self.poses[key].right_plus(delta)
            proposed, new_residuals, new_scales = self._evaluate(candidate)
            if proposed < cost:
                improvement = (cost - proposed) / max(cost, 1e-12)
                self.poses = candidate
                cost, residuals, scales = proposed, new_residuals, new_scales
                damping = max(damping / 3.0, 1e-12)
                system = None
                if improvement < config["relative_cost_tolerance"]:
                    converged = True
                    break
            else:
                damping = min(damping * 10.0, 1e12)
        return OptimizationResult(initial, cost, iterations, converged)

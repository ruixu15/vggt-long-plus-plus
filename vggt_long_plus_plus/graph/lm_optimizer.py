from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, eye
from scipy.sparse.linalg import lsmr, spsolve

from .factor_graph import FactorGraph
from .factors import NodeKey


@dataclass(frozen=True)
class LMIteration:
    iteration: int
    damping: float
    total_cost: float
    costs: dict[str, float]
    step_norm: float
    accepted: bool


@dataclass(frozen=True)
class LMResult:
    cost_before: float
    cost_after: float
    iterations: tuple[LMIteration, ...]
    converged: bool


@dataclass(frozen=True)
class Linearization:
    jacobian: csr_matrix
    residual: np.ndarray

    @cached_property
    def gradient(self) -> np.ndarray:
        return self.jacobian.T @ self.residual

    @cached_property
    def normal(self) -> csc_matrix:
        return (self.jacobian.T @ self.jacobian).tocsc()


def _huber(residual: np.ndarray, delta: float) -> tuple[float, float]:
    norm = float(np.linalg.norm(residual))
    weight = 1.0 if norm <= delta else delta / norm
    cost = 0.5 * norm * norm if norm <= delta else delta * (norm - 0.5 * delta)
    return float(np.sqrt(weight)), cost


class LMOptimizer:
    def __init__(
        self,
        max_iterations=30,
        lambda_initial=1e-6,
        huber_delta=1.0,
        linear_solver="normal_equations",
        relative_cost_tolerance=1.0e-6,
    ):
        self.max_iterations = max_iterations
        self.lambda_initial = lambda_initial
        self.huber_delta = huber_delta
        self.linear_solver = linear_solver
        self.relative_cost_tolerance = float(relative_cost_tolerance)

    def _cost(self, graph: FactorGraph) -> tuple[float, dict[str, float]]:
        costs: dict[str, float] = {}
        for factor in graph.factors:
            _, robust_cost = _huber(factor.residual(graph), self.huber_delta)
            costs[factor.semantic_type] = (
                costs.get(factor.semantic_type, 0.0) + factor.weight * robust_cost
            )
        return sum(costs.values()), costs

    def _linearize(
        self,
        graph: FactorGraph,
        keys: list[NodeKey],
    ) -> Linearization:
        offsets = {key: index * 7 for index, key in enumerate(keys)}
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        rhs: list[float] = []
        row = 0
        for factor in graph.factors:
            raw_residual, analytic = factor.linearize(graph)
            robust_scale, _ = _huber(raw_residual, self.huber_delta)
            weighted_scale = np.sqrt(factor.weight) * robust_scale
            residual = weighted_scale * raw_residual
            rhs.extend(residual)
            for key in factor.keys:
                if key not in offsets:
                    continue
                jacobian = weighted_scale * analytic[key]
                local_rows, local_cols = np.nonzero(jacobian)
                rows.extend((row + local_rows).tolist())
                cols.extend((offsets[key] + local_cols).tolist())
                data.extend(jacobian[local_rows, local_cols].tolist())
            row += len(residual)
        jacobian = coo_matrix((data, (rows, cols)), shape=(row, len(keys) * 7)).tocsr()
        return Linearization(jacobian, np.asarray(rhs, dtype=np.float64))

    def _solve(self, linearization: Linearization, damping: float) -> np.ndarray:
        variable_count = linearization.jacobian.shape[1]
        if self.linear_solver == "normal_equations":
            return np.asarray(
                spsolve(
                    linearization.normal + damping * eye(variable_count, format="csc"),
                    -linearization.gradient,
                )
            )
        return np.asarray(
            lsmr(
                linearization.jacobian,
                -linearization.residual,
                damp=np.sqrt(damping),
                atol=1e-10,
                btol=1e-10,
                maxiter=max(100, 2 * variable_count),
            )[0]
        )

    def optimize(self, graph: FactorGraph) -> LMResult:
        """Optimize the window graph with its first node fixing the Sim(3) gauge."""
        keys = graph.variable_keys()
        initial_cost, current_parts = self._cost(graph)
        if not keys or not graph.factors:
            return LMResult(initial_cost, initial_cost, (), True)
        damping = self.lambda_initial
        history = []
        converged = False
        current_cost = initial_cost
        linearization: Linearization | None = None
        for iteration in range(self.max_iterations):
            if linearization is None:
                linearization = self._linearize(graph, keys)
                if np.linalg.norm(linearization.gradient, ord=np.inf) <= 1e-10:
                    converged = True
                    break
            step = self._solve(linearization, damping)
            step_norm = float(np.linalg.norm(step))
            if step_norm < 1e-10:
                converged = True
                break
            old = {key: graph[key] for key in keys}
            for index, key in enumerate(keys):
                graph[key] = old[key].right_plus(step[index * 7 : (index + 1) * 7])
            proposed_cost, proposed_parts = self._cost(graph)
            accepted = np.isfinite(proposed_cost) and proposed_cost < current_cost
            if accepted:
                previous_cost = current_cost
                current_cost = proposed_cost
                current_parts = proposed_parts
                damping = max(damping / 3.0, 1e-12)
                linearization = None
            else:
                for key, value in old.items():
                    graph[key] = value
                damping = min(damping * 10.0, 1e12)
                proposed_parts = current_parts
            history.append(
                LMIteration(
                    iteration,
                    damping,
                    current_cost,
                    proposed_parts,
                    step_norm,
                    accepted,
                )
            )
            relative_improvement = (
                (previous_cost - current_cost) / max(previous_cost, 1e-12)
                if accepted
                else np.inf
            )
            if accepted and relative_improvement < self.relative_cost_tolerance:
                converged = True
                break
        return LMResult(initial_cost, current_cost, tuple(history), converged)

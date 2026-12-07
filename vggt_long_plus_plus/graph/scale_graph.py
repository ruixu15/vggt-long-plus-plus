from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr, spsolve
from scipy.special import huber

from vggt_long_plus_plus.geometry.scale_measurement import (
    FrameScaleRatio,
    window_log_scale_ratio,
)

ScaleNodeKey = tuple[str, int]


@dataclass(frozen=True)
class ScaleEdge:
    """A measured relative log-scale: ``x_a - x_b = log_ratio``."""

    node_a: ScaleNodeKey
    node_b: ScaleNodeKey
    log_ratio: float
    frame_ratios: tuple[FrameScaleRatio, ...]
    semantic_type: str

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(item.frame_id for item in self.frame_ratios)


@dataclass(frozen=True)
class ScaleOptimizationResult:
    cost_before: float
    cost_after: float
    iterations: int
    converged: bool
    connected_local_nodes: int
    connected_keyframe_nodes: int


def relative_scale_edge(
    node_a: ScaleNodeKey,
    node_b: ScaleNodeKey,
    values_a: Mapping[int, np.ndarray],
    values_b: Mapping[int, np.ndarray],
    semantic_type: str,
    confidence: tuple[Mapping[int, np.ndarray], Mapping[int, np.ndarray]] | None = None,
    confidence_threshold_ratio: float = 0.1,
) -> ScaleEdge:
    """Build a unit-weight scale edge using pixel and frame medians."""

    median, frame_ratios = window_log_scale_ratio(
        values_a,
        values_b,
        confidence=confidence,
        confidence_threshold_ratio=confidence_threshold_ratio,
    )
    return ScaleEdge(
        node_a,
        node_b,
        median,
        frame_ratios,
        semantic_type,
    )


class ScaleFactorGraph:
    """Factor graph over local and keyframe context log-scales.

    A node value ``x`` multiplies its raw window geometry by ``exp(x)``. Each
    measured edge contributes ``x_a - x_b`` minus the median of the
    pixel-aligned per-pixel log-scale ratios measured from node ``a`` to node
    ``b``.
    """

    gauge_model = "shared_window_scale"

    def __init__(
        self,
        huber_delta: float,
        max_iterations: int = 20,
        convergence_tolerance: float = 1.0e-9,
        linear_solver: str = "normal_equations",
        metric_prior_weight: float = 0.0,
    ):
        self.huber_delta = float(huber_delta)
        # Weight of a unary prior x = 0 on every free node, i.e. keep each window's
        # raw scale. Useful when the backbone predicts metric scale per window (π⁴);
        # 0 disables it and reproduces the original solver.
        self.metric_prior_weight = float(metric_prior_weight)
        self.max_iterations = int(max_iterations)
        self.convergence_tolerance = float(convergence_tolerance)
        self.linear_solver = linear_solver
        self.local_scales: dict[int, float] = {}
        self.keyframe_scales: dict[int, float] = {}
        self.edges: list[ScaleEdge] = []

    def _node_values(self, node_type: str) -> dict[int, float]:
        return {
            "local": self.local_scales,
            "keyframe": self.keyframe_scales,
        }[node_type]

    def _value(self, key: ScaleNodeKey) -> float:
        return self._node_values(key[0])[key[1]]

    def _set_value(self, key: ScaleNodeKey, value: float) -> None:
        self._node_values(key[0])[key[1]] = float(value)

    def _initial_value(
        self, new_node: ScaleNodeKey, edges: tuple[ScaleEdge, ...]
    ) -> float:
        estimates = []
        for edge in edges:
            if edge.node_a == new_node:
                estimates.append(self._value(edge.node_b) + edge.log_ratio)
            elif edge.node_b == new_node:
                estimates.append(self._value(edge.node_a) - edge.log_ratio)
        return float(np.median(estimates)) if estimates else 0.0

    def add_local_node(
        self, chunk_id: int, log_scale: float = 0.0, edge: ScaleEdge | None = None
    ) -> None:
        chunk_id = int(chunk_id)
        if edge is not None:
            log_scale = self._initial_value(("local", chunk_id), (edge,))
            self.edges.append(edge)
        self.local_scales[chunk_id] = 0.0 if chunk_id == 0 else float(log_scale)

    def add_keyframe_node(self, chunk_id: int, edges: tuple[ScaleEdge, ...]) -> None:
        key = ("keyframe", int(chunk_id))
        self._set_value(key, self._initial_value(key, edges))
        self.edges.extend(edges)

    @staticmethod
    def _connected_nodes(edges, roots):
        adjacency: dict[ScaleNodeKey, set[ScaleNodeKey]] = {}
        for edge in edges:
            adjacency.setdefault(edge.node_a, set()).add(edge.node_b)
            adjacency.setdefault(edge.node_b, set()).add(edge.node_a)
        connected = set(roots)
        stack = list(roots)
        while stack:
            for neighbor in adjacency.get(stack.pop(), ()):
                if neighbor not in connected:
                    connected.add(neighbor)
                    stack.append(neighbor)
        return connected

    def gauge_component(self) -> set[ScaleNodeKey]:
        roots = [("local", 0)] if 0 in self.local_scales else []
        return self._connected_nodes(self.edges, roots)

    @property
    def values(self) -> dict[ScaleNodeKey, float]:
        return {
            **{("local", key): value for key, value in self.local_scales.items()},
            **{("keyframe", key): value for key, value in self.keyframe_scales.items()},
        }

    def conditioned_scales(self, local_scales, extra_edges=()):
        """Return auxiliary scale estimates conditioned on final local gauges."""
        fixed = {("local", key): value for key, value in local_scales.items()}
        edges = [*self.edges, *extra_edges]
        initial = self.values | fixed
        estimates = {}
        for edge in extra_edges:
            for key, neighbor, sign in (
                (edge.node_a, edge.node_b, 1),
                (edge.node_b, edge.node_a, -1),
            ):
                if key not in initial and neighbor in fixed:
                    estimates.setdefault(key, []).append(
                        fixed[neighbor] + sign * edge.log_ratio
                    )
        initial.update(
            {key: float(np.median(values)) for key, values in estimates.items()}
        )
        values, _ = self._solve(initial, fixed, edges)
        return values

    @property
    def fully_connected(self) -> bool:
        return self.values.keys() == self.gauge_component()

    @property
    def edge_counts(self) -> dict[str, int]:
        return dict(Counter(edge.semantic_type for edge in self.edges))

    def optimize(self) -> ScaleOptimizationResult:
        fixed = {("local", 0): 0.0} if 0 in self.local_scales else {}
        values, result = self._solve(self.values, fixed, self.edges)
        for key, value in values.items():
            self._set_value(key, value)
        return result

    def _solve(self, initial, fixed, edges):
        component = self._connected_nodes(edges, fixed)
        local_count = sum(key[0] == "local" for key in component)
        keyframe_count = sum(key[0] == "keyframe" for key in component)
        variable_keys = sorted(component.difference(fixed))
        component_edges = [
            edge
            for edge in edges
            if edge.node_a in component
            and edge.node_b in component
            and not (edge.node_a in fixed and edge.node_b in fixed)
        ]

        offsets = {key: index for index, key in enumerate(variable_keys)}
        rows: list[int] = []
        columns: list[int] = []
        signs: list[float] = []
        for row, edge in enumerate(component_edges):
            for key, sign in ((edge.node_a, 1.0), (edge.node_b, -1.0)):
                if key in offsets:
                    rows.append(row)
                    columns.append(offsets[key])
                    signs.append(sign)
        incidence = coo_matrix(
            (signs, (rows, columns)),
            shape=(len(component_edges), len(variable_keys)),
            dtype=np.float64,
        ).tocsr()
        measurements = np.asarray(
            [
                edge.log_ratio
                - fixed.get(edge.node_a, 0.0)
                + fixed.get(edge.node_b, 0.0)
                for edge in component_edges
            ],
            dtype=np.float64,
        )
        prior = self.metric_prior_weight
        if prior > 0 and variable_keys:
            from scipy.sparse import identity, vstack

            incidence = vstack(
                [incidence, identity(len(variable_keys), format="csr")]
            ).tocsr()
            measurements = np.concatenate([measurements, np.zeros(len(variable_keys))])
        n_edges = len(component_edges)

        def robust_weights(res):
            w = self.huber_delta / np.maximum(np.abs(res), self.huber_delta)
            if prior > 0:
                w[n_edges:] = prior
            return w

        def cost(res):
            c = float(huber(self.huber_delta, res[:n_edges]).sum())
            return c + (
                0.5 * prior * float(np.sum(res[n_edges:] ** 2)) if prior > 0 else 0.0
            )

        state = np.asarray([initial[key] for key in variable_keys], dtype=np.float64)
        residual = incidence @ state - measurements
        cost_before = cost(residual)
        if not variable_keys:
            return dict(fixed), ScaleOptimizationResult(
                cost_before,
                cost_before,
                0,
                True,
                local_count,
                keyframe_count,
            )
        transpose = incidence.T.tocsr()
        converged = False
        completed_iterations = 0
        for iteration in range(self.max_iterations):
            # Robust weights change each iteration; graph connectivity does not.
            weights = robust_weights(residual)
            if self.linear_solver == "normal_equations":
                normal = transpose @ incidence.multiply(weights[:, None])
                updated = np.asarray(
                    spsolve(normal.tocsc(), transpose @ (weights * measurements))
                )
            else:
                scales = np.sqrt(weights)
                system = incidence.multiply(scales[:, None]).tocsr()
                updated = np.asarray(
                    lsmr(
                        system,
                        scales * measurements,
                        atol=1.0e-12,
                        btol=1.0e-12,
                        maxiter=max(100, 2 * len(variable_keys)),
                    )[0]
                )
            completed_iterations = iteration + 1
            if not np.isfinite(updated).all():
                raise FloatingPointError("Scale solver returned a non-finite solution")
            converged = bool(
                np.linalg.norm(updated - state) <= self.convergence_tolerance
            )
            state = updated
            residual = incidence @ state - measurements
            if converged:
                break

        values = dict(fixed)
        values.update(zip(variable_keys, map(float, state), strict=True))
        return values, ScaleOptimizationResult(
            cost_before,
            cost(residual),
            completed_iterations,
            converged,
            local_count,
            keyframe_count,
        )

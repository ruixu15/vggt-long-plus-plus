"""Reusable depth normal equations with residual-driven local updates."""

from __future__ import annotations

import numpy as np
from numba import njit

from vggt_long_plus_plus.geometry.depth_solver import _matvec, _pcg, _system


@njit(cache=True, nogil=True)
def _degrees(size, source, target, weight):
    counts = np.zeros(size, np.int64)
    for a, b, w in zip(source, target, weight):
        if a >= 0 and w != 0:
            counts[a] += 1
            counts[b] += 1
    return counts


@njit(cache=True, nogil=True)
def _adjacency(counts, source, target, weight):
    size = len(counts)
    offsets = np.empty(size + 1, np.int64)
    offsets[0] = 0
    offsets[1:] = np.cumsum(counts)
    cursor = offsets[:-1].copy()
    neighbors = np.empty(offsets[-1], np.int64)
    weights = np.empty(offsets[-1])
    for a, b, w in zip(source, target, weight):
        if a >= 0 and w != 0:
            neighbors[cursor[a]], weights[cursor[a]] = b, w
            cursor[a] += 1
            neighbors[cursor[b]], weights[cursor[b]] = a, w
            cursor[b] += 1
    return offsets, neighbors, weights


@njit(cache=True, nogil=True)
def _right_hand_side(size, source, target, weight, delta):
    rhs = np.zeros(size)
    for a, b, w, d in zip(source, target, weight, delta):
        rhs[b] += w * d
        if a >= 0:
            rhs[a] -= w * d
    return rhs


@njit(cache=True, nogil=True)
def _append_observations(diagonal, active, degrees, source, target, weight):
    for a, b, w in zip(source, target, weight):
        diagonal[b] += w
        active[b] |= w > 0
        if a >= 0:
            diagonal[a] += w
            active[a] |= w > 0
            if w != 0:
                degrees[a] += 1
                degrees[b] += 1


@njit(cache=True, nogil=True)
def _restricted_pcg(diagonal, offsets, neighbors, weights, nodes, positions, rhs, tol2):
    """Solve for a correction with the current exterior solution held fixed."""
    residual = rhs[nodes].copy()
    inverse = 1 / diagonal[nodes]
    direction = residual * inverse
    product = np.dot(residual, direction)
    step = np.zeros(len(nodes))
    projected = np.empty(len(nodes))
    for _ in range(10 * len(nodes)):
        if np.dot(residual, residual) <= tol2:
            return step
        for i, node in enumerate(nodes):
            value = diagonal[node] * direction[i]
            for edge in range(offsets[node], offsets[node + 1]):
                j = positions[neighbors[edge]]
                if j >= 0:
                    value -= weights[edge] * direction[j]
            projected[i] = value
        alpha = product / np.dot(direction, projected)
        step += alpha * direction
        residual -= alpha * projected
        preconditioned = residual * inverse
        next_product = np.dot(residual, preconditioned)
        direction = preconditioned + (next_product / product) * direction
        product = next_product
    raise RuntimeError("Incremental depth PCG did not converge")


@njit(cache=True, nogil=True)
def _apply_update(diagonal, offsets, neighbors, weights, nodes, step, state, residual):
    for i, node in enumerate(nodes):
        state[node] += step[i]
        residual[node] -= diagonal[node] * step[i]
        for edge in range(offsets[node], offsets[node + 1]):
            residual[neighbors[edge]] += weights[edge] * step[i]


class RegionalDepthSystem:
    """Select the active region from the residual of the full depth graph."""

    def __init__(self, areas, source, target, weight):
        self.source, self.target, self.weight = source, target, weight
        self.diagonal, _, self.active = _system(
            np.asarray(areas, dtype=np.float64),
            source,
            target,
            weight,
            np.zeros(len(weight)),
        )
        self.degrees = _degrees(len(areas), source, target, weight)
        self.adjacency = None

    def extend(self, new_areas, source, target, weight):
        self.diagonal = np.r_[self.diagonal, np.asarray(new_areas, dtype=np.float64)]
        self.active = np.r_[self.active, np.zeros(len(new_areas), dtype=bool)]
        self.degrees = np.r_[self.degrees, np.zeros(len(new_areas), dtype=np.int64)]
        _append_observations(
            self.diagonal, self.active, self.degrees, source, target, weight
        )
        self.source = np.r_[self.source, source]
        self.target = np.r_[self.target, target]
        self.weight = np.r_[self.weight, weight]
        self.adjacency = None

    def solve(self, delta, initial=None):
        size = len(self.diagonal)
        state = np.zeros(size)
        if initial is not None:
            state[: len(initial)] = initial
        state[~self.active] = 0
        rhs = _right_hand_side(size, self.source, self.target, self.weight, delta)
        rhs_norm2 = float(rhs @ rhs)
        if rhs_norm2 == 0:
            state.fill(0)
            return state

        threshold = 1e-12 * rhs_norm2
        selected = np.zeros(size, dtype=bool)
        residual = rhs - _matvec(
            self.diagonal, self.source, self.target, self.weight, state
        )
        # Reserve half the squared residual tolerance for the exterior.
        cutoff = np.sqrt(threshold / (2 * size))
        while float(residual @ residual) > threshold:
            selected |= np.abs(residual) >= cutoff
            nodes = np.flatnonzero(selected)
            # Switch to a full scan when it touches fewer edges.
            incident = np.sum(self.degrees[nodes])
            if initial is None or incident >= len(self.weight):
                state, status = _pcg(
                    self.diagonal,
                    self.source,
                    self.target,
                    self.weight,
                    rhs,
                    self.active,
                    state,
                )
                if status:
                    raise RuntimeError("Incremental depth PCG did not converge")
                residual = rhs - _matvec(
                    self.diagonal, self.source, self.target, self.weight, state
                )
                if float(residual @ residual) > threshold:
                    raise RuntimeError("Depth solve failed its global residual check")
                break
            if self.adjacency is None:
                self.adjacency = _adjacency(
                    self.degrees, self.source, self.target, self.weight
                )
            offsets, neighbors, weights = self.adjacency
            positions = np.full(size, -1, dtype=np.int64)
            positions[nodes] = np.arange(len(nodes))
            step = _restricted_pcg(
                self.diagonal,
                offsets,
                neighbors,
                weights,
                nodes,
                positions,
                residual,
                threshold / 2,
            )
            _apply_update(
                self.diagonal,
                offsets,
                neighbors,
                weights,
                nodes,
                step,
                state,
                residual,
            )
            if float(residual @ residual) <= threshold:
                # Check the original equations independently of PCG roundoff.
                residual = rhs - _matvec(
                    self.diagonal, self.source, self.target, self.weight, state
                )
        return state

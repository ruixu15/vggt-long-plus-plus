"""Matrix-free Jacobi PCG for area-anchored depth-layer observations."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _system(areas, source, target, weight, delta):
    diagonal = areas.copy()
    rhs = np.zeros(len(areas))
    active = np.zeros(len(areas), np.bool_)
    for edge in range(len(weight)):
        a, b, w = source[edge], target[edge], weight[edge]
        diagonal[b] += w
        rhs[b] += w * delta[edge]
        active[b] |= w > 0
        if a >= 0:
            diagonal[a] += w
            rhs[a] -= w * delta[edge]
            active[a] |= w > 0
    return diagonal, rhs, active


@njit(cache=True, nogil=True)
def _matvec(diagonal, source, target, weight, value):
    result = diagonal * value
    for edge in range(len(weight)):
        a, b, w = source[edge], target[edge], weight[edge]
        if a >= 0:
            result[a] -= w * value[b]
            result[b] -= w * value[a]
    return result


@njit(cache=True, nogil=True)
def _pcg(diagonal, source, target, weight, rhs, active, state):
    # The objective is ||sqrt(W)(Bx-d)||² + ||sqrt(area)x||².
    # Its normal matrix is diag(area + degree) minus weighted adjacency.
    # Keep the same relative residual tolerance as the sparse CG solve.
    threshold = 1e-12 * np.dot(rhs, rhs)
    if threshold == 0:
        return np.zeros_like(state), 0
    inverse = np.zeros(len(state))
    for i in range(len(state)):
        if active[i]:
            inverse[i] = 1 / diagonal[i]
        else:
            state[i] = 0
    residual = rhs - _matvec(diagonal, source, target, weight, state)
    preconditioned = residual * inverse
    direction = preconditioned.copy()
    product = np.dot(residual, preconditioned)
    max_iterations = 10 * active.sum()
    for _ in range(max_iterations):
        if np.dot(residual, residual) < threshold:
            return state, 0
        projected = _matvec(diagonal, source, target, weight, direction)
        step = product / np.dot(direction, projected)
        # Fusing vector updates avoids temporaries and repeated memory passes.
        for i in range(len(state)):
            state[i] += step * direction[i]
            residual[i] -= step * projected[i]
            preconditioned[i] = residual[i] * inverse[i]
        next_product = np.dot(residual, preconditioned)
        ratio = next_product / product
        for i in range(len(state)):
            direction[i] = preconditioned[i] + ratio * direction[i]
        product = next_product
    return state, max_iterations


def solve_layer_corrections(areas, source, target, weight, delta, *, initial=None):
    """Fit layer corrections; source -1 denotes a fixed boundary.

    Edges supply the matrix action directly, without assembling or slicing a
    sparse matrix. Unsupported layers stay at zero. ``initial`` is the previous
    solution in the same layer ordering and is never modified.
    """
    areas = np.asarray(areas, dtype=np.float64)
    source = np.asarray(source, dtype=np.intp)
    target = np.asarray(target, dtype=np.intp)
    weight = np.asarray(weight, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    diagonal, rhs, active = _system(areas, source, target, weight, delta)
    state = (
        np.zeros(len(areas))
        if initial is None
        else np.array(initial, dtype=np.float64, copy=True)
    )
    state, status = _pcg(diagonal, source, target, weight, rhs, active, state)
    if status != 0:
        raise RuntimeError(f"Depth layer solve did not converge: {status}")
    return state, active

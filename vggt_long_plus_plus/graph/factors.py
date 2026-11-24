from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from vggt_long_plus_plus.geometry.sim3 import Sim3, matrix_exp_integral, skew

NodeKey = tuple[str, int]


class State(Protocol):
    def __getitem__(self, key: NodeKey) -> Sim3: ...


@dataclass(frozen=True)
class Factor:
    weight: float

    @property
    def keys(self) -> tuple[NodeKey, ...]:
        raise NotImplementedError

    @property
    def semantic_type(self) -> str:
        raise NotImplementedError

    def residual(self, state: State) -> np.ndarray:
        raise NotImplementedError

    def analytic_jacobians(self, state: State) -> dict[NodeKey, np.ndarray]:
        """Right-perturbation Jacobians for every incident node."""
        raise NotImplementedError

    def linearize(self, state: State) -> tuple[np.ndarray, dict[NodeKey, np.ndarray]]:
        residual = self.residual(state)
        return residual, self.analytic_jacobians(state)


@dataclass(frozen=True)
class LocalPoseFactor(Factor):
    frame_a: int
    frame_b: int
    measurement_a_to_b: Sim3
    _measurement_inverse: Sim3 = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(
            self, "_measurement_inverse", self.measurement_a_to_b.inverse()
        )

    @property
    def keys(self):
        return (("frame", self.frame_a), ("frame", self.frame_b))

    @property
    def semantic_type(self):
        return "local"

    def residual(self, state: State) -> np.ndarray:
        predicted = state[self.keys[0]].inverse().compose(state[self.keys[1]])
        return self._measurement_inverse.compose(predicted).log()

    def analytic_jacobians(self, state: State):
        return _relative_sim3_linearization(
            state, self.keys, self._measurement_inverse
        )[1]

    def linearize(self, state: State):
        return _relative_sim3_linearization(state, self.keys, self._measurement_inverse)


@dataclass(frozen=True)
class LoopFactor(Factor):
    """A full Sim(3) constraint between two local-window coordinates."""

    window_a: int
    window_b: int
    measurement_b_to_a: Sim3
    _measurement_inverse: Sim3 = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(
            self, "_measurement_inverse", self.measurement_b_to_a.inverse()
        )

    @property
    def keys(self):
        return (("frame", self.window_a), ("frame", self.window_b))

    @property
    def semantic_type(self):
        return "loop"

    def residual(self, state: State) -> np.ndarray:
        predicted_b_to_a = state[self.keys[0]].inverse().compose(state[self.keys[1]])
        return self._measurement_inverse.compose(predicted_b_to_a).log()

    def analytic_jacobians(self, state: State):
        return _relative_sim3_linearization(
            state, self.keys, self._measurement_inverse
        )[1]

    def linearize(self, state: State):
        return _relative_sim3_linearization(state, self.keys, self._measurement_inverse)


def _relative_sim3_linearization(
    state: State, keys: tuple[NodeKey, ...], measurement_inverse: Sim3
) -> tuple[np.ndarray, dict[NodeKey, np.ndarray]]:
    predicted = state[keys[0]].inverse().compose(state[keys[1]])
    error = measurement_inverse.compose(predicted)
    residual = error.log()
    target_jacobian = _sim3_right_log_jacobian_inverse(residual)
    # J_r^-1(-x) = J_r^-1(x) - ad_x; one integral and solve serve both sides.
    source_jacobian = -(
        (target_jacobian - _sim3_ad(residual)) @ _sim3_adjoint(measurement_inverse)
    )
    return residual, {
        keys[0]: source_jacobian,
        keys[1]: target_jacobian,
    }


def _sim3_ad(tangent: np.ndarray) -> np.ndarray:
    omega = np.asarray(tangent[:3], dtype=np.float64)
    upsilon = np.asarray(tangent[3:6], dtype=np.float64)
    sigma = float(tangent[6])
    omega_hat = skew(omega)
    result = np.zeros((7, 7), dtype=np.float64)
    result[:3, :3] = omega_hat
    result[3:6, :3] = skew(upsilon)
    result[3:6, 3:6] = omega_hat + sigma * np.eye(3)
    result[3:6, 6] = -upsilon
    return result


def _sim3_adjoint(transform: Sim3) -> np.ndarray:
    result = np.zeros((7, 7), dtype=np.float64)
    result[:3, :3] = transform.rotation
    result[3:6, :3] = skew(transform.translation) @ transform.rotation
    result[3:6, 3:6] = transform.scale * transform.rotation
    result[3:6, 6] = -transform.translation
    result[6, 6] = 1.0
    return result


def _sim3_right_log_jacobian_inverse(tangent: np.ndarray) -> np.ndarray:
    # J_r = integral exp(-t ad_x) dt gives a stable Jacobian across residual sizes.
    return np.linalg.solve(matrix_exp_integral(-_sim3_ad(tangent)), np.eye(7))

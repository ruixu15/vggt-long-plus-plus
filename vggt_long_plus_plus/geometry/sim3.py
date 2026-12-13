from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


@njit(cache=True, nogil=True)
def matrix_exp_integral(algebra: np.ndarray) -> np.ndarray:
    """Integral_0^1 exp(t A) dt, stable even when A is singular."""
    size = len(algebra)
    magnitude = np.max(np.sum(np.abs(algebra), axis=1))
    squarings = 0 if magnitude <= 1.0 else int(np.ceil(np.log2(magnitude)))
    reduced = algebra / 2.0**squarings
    identity = np.eye(size)
    result = identity.copy()
    term = identity.copy()
    for denominator in range(2, 32):
        term = term @ reduced / denominator
        result = result + term
        if np.linalg.norm(term) <= 1e-15 * np.linalg.norm(result):
            break
    exponential = identity + reduced @ result
    for _ in range(squarings):
        result = 0.5 * (identity + exponential) @ result
        exponential = exponential @ exponential
    return result


@dataclass(frozen=True)
class Sim3:
    """Similarity transform x_out = s R x_in + t."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "rotation", np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        )
        object.__setattr__(
            self,
            "translation",
            np.asarray(self.translation, dtype=np.float64).reshape(3),
        )

    @classmethod
    def identity(cls) -> "Sim3":
        return cls(1.0, np.eye(3), np.zeros(3))

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "Sim3":
        matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
        scaled_rotation = matrix[:3, :3]
        scale = float(np.cbrt(np.linalg.det(scaled_rotation)))
        rotation = scaled_rotation / scale
        u, _, vt = np.linalg.svd(rotation)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        return cls(scale, rotation, matrix[:3, 3])

    @classmethod
    def exp(cls, tangent: np.ndarray) -> "Sim3":
        tangent = np.asarray(tangent, dtype=np.float64).reshape(7)
        omega, upsilon, sigma = tangent[:3], tangent[3:6], float(tangent[6])
        scale = float(np.exp(sigma))
        rotation = Rotation.from_rotvec(omega).as_matrix()
        algebra = skew(omega) + sigma * np.eye(3)
        v_matrix = matrix_exp_integral(algebra)
        return cls(scale, rotation, v_matrix @ upsilon)

    def log(self) -> np.ndarray:
        sigma = float(np.log(self.scale))
        omega = Rotation.from_matrix(self.rotation).as_rotvec()
        algebra = skew(omega) + sigma * np.eye(3)
        v_matrix = matrix_exp_integral(algebra)
        upsilon = np.linalg.solve(v_matrix, self.translation)
        return np.concatenate((omega, upsilon, [sigma]))

    @property
    def matrix(self) -> np.ndarray:
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = self.scale * self.rotation
        result[:3, 3] = self.translation
        return result

    def inverse(self) -> "Sim3":
        inv_scale = 1.0 / self.scale
        inv_rotation = self.rotation.T
        return Sim3(
            inv_scale, inv_rotation, -inv_scale * inv_rotation @ self.translation
        )

    def rescaled(self, factor: float) -> "Sim3":
        """Scale output coordinates about the world origin."""
        if factor == 1.0:
            return self
        return Sim3(factor * self.scale, self.rotation, factor * self.translation)

    def compose(self, other: "Sim3") -> "Sim3":
        return Sim3(
            self.scale * other.scale,
            self.rotation @ other.rotation,
            self.translation + self.scale * self.rotation @ other.translation,
        )

    def transform(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return points @ (self.scale * self.rotation).T + self.translation

    def right_plus(self, delta: np.ndarray) -> "Sim3":
        return self.compose(Sim3.exp(delta))

    def rotation_angle_deg(self) -> float:
        return float(np.degrees(Rotation.from_matrix(self.rotation).magnitude()))

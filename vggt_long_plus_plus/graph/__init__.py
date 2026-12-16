from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizationResult:
    cost_before: float
    cost_after: float
    iterations: int
    converged: bool

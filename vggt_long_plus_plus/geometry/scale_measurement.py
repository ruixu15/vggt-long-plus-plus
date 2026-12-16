"""Scalar observations for shared-frame window scale estimation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _median_log_ratio(a, b):
    # The two central order statistics suffice since log is monotone.
    ratios = b.astype(np.float64) / a
    lower, upper = (ratios.size - 1) // 2, ratios.size // 2
    ratios.partition((lower, upper))
    return 0.5 * (np.log(ratios[lower]) + np.log(ratios[upper]))


def window_log_scale_ratio(
    values_a: Mapping[int, np.ndarray],
    values_b: Mapping[int, np.ndarray],
    confidence: tuple[Mapping[int, np.ndarray], Mapping[int, np.ndarray]] | None = None,
    confidence_threshold_ratio: float = 0.1,
) -> tuple[float, tuple[int, ...]]:
    """Take the median log depth ratio over pixels, then over shared frames."""
    ratios = {}
    for frame in sorted(values_a.keys() & values_b.keys()):
        a, b = values_a[frame], values_b[frame]
        valid = np.isfinite(a) & (a > 0) & np.isfinite(b) & (b > 0)
        if confidence is not None:
            valid &= paired_confidence_mask(
                confidence[0][frame],
                confidence[1][frame],
                confidence_threshold_ratio,
            )
        if valid.any():
            ratios[frame] = _median_log_ratio(a[valid], b[valid])
    if not ratios:
        raise ValueError("Shared windows have no scale observations")
    return float(np.median(list(ratios.values()))), tuple(ratios)


def confidence_mask(confidence, ratio: float):
    """Select finite observations above a fraction of their median confidence."""
    valid = np.isfinite(confidence)
    if valid.any():
        valid &= confidence > ratio * np.median(confidence[valid])
    return valid


def paired_confidence_threshold(confidence_a, confidence_b, ratio: float) -> float:
    """One threshold from finite full-frame confidence observations."""
    finite_a, finite_b = np.isfinite(confidence_a), np.isfinite(confidence_b)
    if not finite_a.any() or not finite_b.any():
        return float("inf")
    return float(
        ratio
        * min(np.median(confidence_a[finite_a]), np.median(confidence_b[finite_b]))
    )


def paired_confidence_mask(confidence_a, confidence_b, ratio: float):
    threshold = paired_confidence_threshold(confidence_a, confidence_b, ratio)
    return (
        np.isfinite(confidence_a)
        & np.isfinite(confidence_b)
        & (confidence_a > threshold)
        & (confidence_b > threshold)
    )

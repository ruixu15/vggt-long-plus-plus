"""Scalar observations for shared-frame window scale estimation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numba.extending import register_jitable


def get_scale_confidence_threshold_ratio(config: Mapping) -> float:
    """Return the shared lower-median confidence ratio for scale filtering."""

    return float(config.get("alignment", {}).get("confidence_threshold_ratio", 0.1))


@dataclass(frozen=True)
class FrameScaleRatio:
    frame_id: int
    log_ratio: float
    valid_count: int


@register_jitable
def _median_log_ratio(numerator, denominator):
    """Shared numerical kernel for nonempty, finite positive observations."""
    values = numerator.astype(np.float64) / denominator
    if not np.isfinite(values).all() or np.any(values == 0):
        # Preserve ordering when the quotient over/underflows float64.
        return np.median(
            np.log(numerator.astype(np.float64))
            - np.log(denominator.astype(np.float64))
        )
    lower, upper = (values.size - 1) // 2, values.size // 2
    values = np.partition(values, (lower, upper))
    return 0.5 * (np.log(values[lower]) + np.log(values[upper]))


def frame_log_scale_ratio(
    values_b: np.ndarray,
    values_a: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[float | None, int]:
    """Return the median per-pixel log-scale ratio for one shared frame."""

    numerator = np.asarray(values_b)
    denominator = np.asarray(values_a)
    if numerator.ndim == 3 and numerator.shape[-1] == 1:
        numerator = numerator[..., 0]
    if denominator.ndim == 3 and denominator.shape[-1] == 1:
        denominator = denominator[..., 0]
    valid = (
        np.isfinite(numerator)
        & (numerator > 0.0)
        & np.isfinite(denominator)
        & (denominator > 0.0)
    )
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    if not np.any(valid):
        return None, 0
    numerator = numerator[valid]
    denominator = denominator[valid]
    with np.errstate(over="ignore", under="ignore"):
        return float(_median_log_ratio(numerator, denominator)), int(numerator.size)


def window_log_scale_ratio(
    values_a: Mapping[int, np.ndarray],
    values_b: Mapping[int, np.ndarray],
    confidence: tuple[Mapping[int, np.ndarray], Mapping[int, np.ndarray]] | None = None,
    confidence_threshold_ratio: float = 0.1,
) -> tuple[float, tuple[FrameScaleRatio, ...]]:
    """Return a median across frames of pixel-aligned log-scale ratios."""

    shared_frame_ids = sorted(set(values_a).intersection(values_b))

    frame_ratios = []
    for frame_id in shared_frame_ids:
        confidence_mask = None
        if confidence is not None:
            confidence_a = np.asarray(confidence[0][frame_id])
            confidence_b = np.asarray(confidence[1][frame_id])
            if confidence_a.ndim == 3 and confidence_a.shape[-1] == 1:
                confidence_a = confidence_a[..., 0]
            if confidence_b.ndim == 3 and confidence_b.shape[-1] == 1:
                confidence_b = confidence_b[..., 0]
            confidence_mask = paired_confidence_mask(
                confidence_a, confidence_b, confidence_threshold_ratio
            )
        log_ratio, valid_count = frame_log_scale_ratio(
            values_b[frame_id],
            values_a[frame_id],
            confidence_mask,
        )
        if log_ratio is not None:
            frame_ratios.append(FrameScaleRatio(frame_id, log_ratio, valid_count))

    if not frame_ratios:
        raise ValueError("Shared windows have no scale observations")
    ratios = tuple(frame_ratios)
    return float(np.median([item.log_ratio for item in ratios])), ratios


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

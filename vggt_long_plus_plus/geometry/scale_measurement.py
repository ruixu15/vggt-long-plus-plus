"""Shared depth observations and relative window scales."""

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
    confidence_threshold_ratio: float | None = 0.1,
) -> tuple[float, tuple[int, ...]]:
    """Take the median log depth ratio over pixels, then over shared frames."""
    ratios = {
        frame: _median_log_ratio(a[valid], b[valid])
        for frame, _, a, b, valid in shared_depth_pixels(
            values_a, values_b, confidence, confidence_threshold_ratio
        )
    }
    if not ratios:
        raise ValueError("Shared windows have no scale observations")
    return float(np.median(list(ratios.values()))), tuple(ratios)


def shared_depth_pixels(depth_a, depth_b, confidence, ratio, frame_pairs=None):
    """Pair observations of the same image by frame ID or loop slot."""
    if frame_pairs is None:
        frame_pairs = ((f, f) for f in sorted(depth_a.keys() & depth_b.keys()))
    for i, j in frame_pairs:
        a, b = depth_a[i], depth_b[j]
        valid = np.isfinite(a) & (a > 0) & np.isfinite(b) & (b > 0)
        if confidence is not None and ratio is not None:
            valid &= paired_confidence_mask(confidence[0][i], confidence[1][j], ratio)
        if valid.any():
            yield i, j, a, b, valid


def valid_depth_mask(depth, confidence, ratio):
    valid = np.isfinite(depth) & (depth > 0)
    if ratio is not None:
        finite = np.isfinite(confidence)
        if finite.any():
            finite &= confidence > ratio * np.median(confidence[finite])
        valid &= finite
    return valid


def paired_confidence_mask(confidence_a, confidence_b, ratio: float):
    """Use the lower of the two full-frame medians for both observations."""
    finite_a, finite_b = np.isfinite(confidence_a), np.isfinite(confidence_b)
    valid = finite_a & finite_b
    if valid.any():
        median = min(
            np.median(confidence_a[finite_a]), np.median(confidence_b[finite_b])
        )
        threshold = float(ratio * median)
        valid &= (confidence_a > threshold) & (confidence_b > threshold)
    return valid

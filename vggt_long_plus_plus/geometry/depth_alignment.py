"""Depth regions with gauge-invariant median log observations.

Corrections deform mapping geometry along camera rays. Camera registration,
adaptation and the window scale graph use the original predictions.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
from numba import njit

from .depth_solver import solve_layer_corrections
from .scale_measurement import confidence_mask, paired_confidence_mask

ContextKey = tuple[str, int]  # chunk type and ID
LayerKey = tuple[ContextKey, int, int]  # context, frame or loop slot, label


@dataclass(frozen=True)
class RegionEdge:
    source: LayerKey
    target: LayerKey
    weight: float
    log_ratio: float = 0.0  # log(raw source depth / raw target depth)


@dataclass
class DepthLayers:
    labels: np.ndarray  # zero means invalid or low confidence
    log_scales: np.ndarray  # label-indexed; label zero keeps the identity

    @cached_property
    def pixel_counts(self):
        """Pixel counts for the fixed segmentation, including label zero."""
        return np.bincount(self.labels.ravel(), minlength=len(self.log_scales))


@dataclass(frozen=True)
class RegionFactors:
    key: ContextKey
    frames: dict[int, np.ndarray]  # area fractions of positive labels
    edges: tuple[RegionEdge, ...]


@dataclass
class RegionalContext:
    key: ContextKey
    frames: dict[int, DepthLayers]
    temporal_edges: tuple[RegionEdge, ...]
    inter_edges: tuple[RegionEdge, ...]

    def factors(self) -> RegionFactors:
        """Transfer layer areas and scalar observations to the graph."""
        return RegionFactors(
            self.key,
            {
                frame: layers.pixel_counts[1:] / layers.labels.size
                for frame, layers in self.frames.items()
            },
            self.temporal_edges + self.inter_edges,
        )


def _map2d(value):
    value = np.asarray(value)
    if value.ndim == 3 and value.shape[-1] == 1:
        value = value[..., 0]
    return value


@njit(cache=True, nogil=True)
def _root(parent, index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


@njit(cache=True, nogil=True)
def _depth_edges(log_depth, valid):
    height, width = log_depth.shape
    count = log_depth.size
    source = np.empty(2 * count, np.int32)
    target = np.empty(2 * count, np.int32)
    weights = np.empty(2 * count, np.float64)
    edges = 0
    for y in range(height):
        for x in range(width):
            if not valid[y, x]:
                continue
            for dy, dx in ((0, 1), (1, 0)):
                yy, xx = y + dy, x + dx
                if yy < height and xx < width and valid[yy, xx]:
                    source[edges], target[edges] = y * width + x, yy * width + xx
                    weights[edges] = abs(log_depth[y, x] - log_depth[yy, xx])
                    edges += 1
    return source[:edges], target[:edges], weights[:edges]


@njit(cache=True, nogil=True)
def _merge_layers(valid, source, target, weights, order, scale):
    """Felzenszwalb merging in sorted four-neighbor log-depth order."""
    count = valid.size
    parent = np.arange(count, dtype=np.int32)
    sizes = np.ones(count, np.int32)
    internal = np.zeros(count)
    for edge in order:
        a, b = _root(parent, source[edge]), _root(parent, target[edge])
        weight = weights[edge]
        if a != b and weight <= min(
            internal[a] + scale / sizes[a], internal[b] + scale / sizes[b]
        ):
            if sizes[a] < sizes[b]:
                a, b = b, a
            parent[b] = a
            sizes[a] += sizes[b]
            internal[a] = weight
    labels = np.zeros(count, np.int32)
    root_labels = np.zeros(count, np.int32)
    next_label = 0
    for index in range(count):
        if valid.flat[index]:
            root = _root(parent, index)
            if root_labels[root] == 0:
                next_label += 1
                root_labels[root] = next_label
            labels[index] = root_labels[root]
    return labels.reshape(valid.shape), next_label


def segment_depth(
    depth, confidence, *, segmentation_scale=0.5, confidence_threshold_ratio=0.1
):
    depth = _map2d(depth).astype(np.float64, copy=False)
    confidence = _map2d(confidence)
    valid = (
        np.isfinite(depth)
        & (depth > 0)
        & confidence_mask(confidence, confidence_threshold_ratio)
    )
    log_depth = np.zeros(depth.shape, np.float64)
    np.log(depth, out=log_depth, where=valid)
    source, target, weights = _depth_edges(log_depth, valid)
    # Order edges with NumPy's native sort, then merge connected regions.
    labels, count = _merge_layers(
        valid, source, target, weights, np.argsort(weights), segmentation_scale
    )
    return DepthLayers(labels, np.zeros(count + 1))


def _layer_intersections(first, second, valid=None):
    """Group pixels by their pair of positive labels."""
    a, b = first.labels.ravel(), second.labels.ravel()
    accepted = (a > 0) & (b > 0)
    if valid is not None:
        accepted &= valid
    pixels = np.flatnonzero(accepted)
    if not pixels.size:
        return pixels, np.zeros(1, dtype=np.intp), pixels
    count_b = len(second.log_scales)
    codes = a[pixels].astype(np.int64) * count_b + b[pixels]
    order = np.argsort(codes, kind="stable")
    codes, pixels = codes[order], pixels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    return codes[starts], np.r_[starts, len(codes)], pixels


def layer_matches(first: DepthLayers, second: DepthLayers, iou_threshold: float):
    """Yield matching labels, IoU and grouped intersection pixels."""
    codes, offsets, pixels = _layer_intersections(first, second)
    count_b = len(second.log_scales)
    labels_a, labels_b = np.divmod(codes, count_b)
    intersection = np.diff(offsets)
    iou = intersection / (
        first.pixel_counts[labels_a] + second.pixel_counts[labels_b] - intersection
    )
    for index in np.flatnonzero(iou >= iou_threshold):
        yield (
            int(labels_a[index]),
            int(labels_b[index]),
            float(iou[index]),
            pixels[offsets[index] : offsets[index + 1]],
        )


@njit(cache=True, nogil=True)
def _layer_log_ratios(a, b, pixels, offsets):
    """Reduce each intersection in log space using one scratch array."""
    ratios = np.empty(len(offsets) - 1)
    for index in range(len(ratios)):
        selected = pixels[offsets[index] : offsets[index + 1]]
        values = np.empty(len(selected))
        for i, pixel in enumerate(selected):
            values[i] = np.log(np.float64(a[pixel])) - np.log(np.float64(b[pixel]))
        ratios[index] = np.median(values)
    return ratios


def depth_layer_observations(
    source,
    target,
    source_depth,
    target_depth,
    confidence,
    *,
    confidence_threshold_ratio,
):
    """Observe every same-image intersection, weighted by its valid pixel area.

    Pixel identity supplies the correspondence; intersection area preserves
    its weight across region splits and merges.
    """
    valid = paired_confidence_mask(
        _map2d(confidence[0]), _map2d(confidence[1]), confidence_threshold_ratio
    ).ravel()
    a, b = _map2d(source_depth).ravel(), _map2d(target_depth).ravel()
    valid &= np.isfinite(a) & (a > 0) & np.isfinite(b) & (b > 0)
    codes, offsets, pixels = _layer_intersections(source, target, valid)
    ratios = _layer_log_ratios(a, b, pixels, offsets)
    for code, count, ratio in zip(codes, np.diff(offsets), ratios):
        src, dst = divmod(int(code), len(target.log_scales))
        yield src, dst, count / a.size, float(ratio)


def shared_depth_edges(
    source,
    target,
    source_depth,
    target_depth,
    confidence,
    *,
    confidence_threshold_ratio,
    frame_pairs=None,
):
    """Observe the same image, optionally indexed by different occurrence IDs."""
    if frame_pairs is None:
        frame_pairs = (
            (f, f) for f in sorted(source.frames.keys() & target.frames.keys())
        )
    for source_frame, target_frame in frame_pairs:
        for src, dst, weight, ratio in depth_layer_observations(
            source.frames[source_frame],
            target.frames[target_frame],
            source_depth[source_frame],
            target_depth[target_frame],
            (confidence[0][source_frame], confidence[1][target_frame]),
            confidence_threshold_ratio=confidence_threshold_ratio,
        ):
            yield RegionEdge(
                (source.key, source_frame, src),
                (target.key, target_frame, dst),
                weight,
                ratio,
            )


def build_regional_context(
    key, output, settings, confidence_threshold_ratio, *, temporal_pairs=None
):
    def segment(frame):
        return segment_depth(
            output.depth[frame],
            output.depth_confidence[frame],
            segmentation_scale=settings.get("segmentation_scale", 0.5),
            confidence_threshold_ratio=confidence_threshold_ratio,
        )

    # Sorting and Numba merging release the GIL; each frame owns its arrays.
    frame_ids = sorted(output.frame_ids)
    with ThreadPoolExecutor(max_workers=8) as executor:
        frames = dict(zip(frame_ids, executor.map(segment, frame_ids)))
    temporal = []
    if temporal_pairs is None:
        # Temporal factors join consecutive observations in the input sequence.
        temporal_pairs = ((a, b) for a, b in pairwise(frames) if b == a + 1)
    for first, second in temporal_pairs:
        for src, dst, iou, pixels in layer_matches(
            frames[first], frames[second], settings.get("temporal_iou_threshold", 0.3)
        ):
            temporal.append(
                RegionEdge(
                    (key, first, src),
                    (key, second, dst),
                    iou * len(pixels) / frames[first].labels.size,
                )
            )
    return RegionalContext(key, frames, tuple(temporal), ())


def align_local_depth(
    chunk_id,
    output,
    previous,
    previous_layers,
    relative_scale,
    settings,
    confidence_threshold_ratio,
):
    """Fit one current window with the previous published correction held fixed."""
    window = build_regional_context(
        ("local", chunk_id), output, settings, confidence_threshold_ratio
    )
    frames = window.frames
    areas, sections = [], {}
    for frame, area in window.factors().frames.items():
        start = len(areas)
        areas.extend(area)
        sections[frame] = slice(start, len(areas))
    source, target, weight, delta = [], [], [], []
    for edge in window.temporal_edges:
        source.append(sections[edge.source[1]].start + edge.source[2] - 1)
        target.append(sections[edge.target[1]].start + edge.target[2] - 1)
        weight.append(edge.weight)
        delta.append(0.0)
    if previous_layers is not None:
        window.inter_edges = tuple(
            shared_depth_edges(
                previous_layers,
                window,
                previous.depth,
                output.depth,
                (previous.depth_confidence, output.depth_confidence),
                confidence_threshold_ratio=confidence_threshold_ratio,
            )
        )
        for edge in window.inter_edges:
            _, frame, src = edge.source
            dst = edge.target[2]
            correction = (
                previous_layers.frames[frame].log_scales[src]
                + edge.log_ratio
                - np.log(relative_scale)
            )
            source.append(-1)
            target.append(sections[frame].start + dst - 1)
            weight.append(edge.weight)
            delta.append(correction)
    corrections, _ = solve_layer_corrections(areas, source, target, weight, delta)
    for frame, layers in frames.items():
        layers.log_scales[1:] = corrections[sections[frame]]
    return window

"""Bidirectional Euclidean distances between actual voxel representatives."""

import numpy as np

from .alignment import point_index, transform
from .geometry import BATCH, THRESHOLDS


def directed(query, target, matrix, backend, workers):
    index = point_index(target, backend, workers)
    total = 0.0
    hits = np.zeros(len(THRESHOLDS), dtype=np.int64)
    for start in range(0, len(query), BATCH):
        distances = index.query(transform(query[start : start + BATCH], matrix))
        total += distances.sum(dtype=np.float64)
        for i, threshold in enumerate(THRESHOLDS):
            hits[i] += np.count_nonzero(distances < threshold)
    return total / len(query), hits / len(query)


def surface_metrics(predicted, reference, rigid, backend="cpu", workers=1):
    if len(predicted):
        acc, precision = directed(predicted, reference, rigid, backend, workers)
        comp, recall = directed(
            reference, predicted, np.linalg.inv(rigid), backend, workers
        )
        metrics = dict(accuracy_m=acc, completeness_m=comp, chamfer_m=(acc + comp) / 2)
    else:
        metrics = dict(accuracy_m=None, completeness_m=None, chamfer_m=None)
        precision = recall = np.zeros(len(THRESHOLDS))
    for t, p, r in zip(THRESHOLDS, precision, recall):
        suffix = f"{round(100 * t)}cm_pct"
        metrics[f"precision_{suffix}"] = 100 * p
        metrics[f"recall_{suffix}"] = 100 * r
        metrics[f"f1_{suffix}"] = 200 * p * r / (p + r) if p + r else 0.0
    return metrics

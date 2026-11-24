"""Evaluate indoor dense reconstruction on the reference pixel grid."""

from pathlib import Path

import numpy as np

from ...config import load_config
from ...storage.rgbd import RGBDSequence
from ...storage.world import WorldPointmaps
from ..inputs import uses_local_chunks
from .metrics import evaluate_point_grids


class PredictionGrid:
    def __init__(self, run, size):
        self.maps, self.size = WorldPointmaps(run), size

    def get_frame_indices(self):
        return self.maps.ids

    def load_point_grid(self):
        import cv2

        w, h = self.size
        points = np.empty((len(self.maps.ids), h, w, 3), dtype=np.float32)
        for slot, (_, xyz) in enumerate(self.maps):
            native = np.nan_to_num(xyz.astype(np.float32), nan=0)
            points[slot] = cv2.resize(native, (w, h), interpolation=cv2.INTER_NEAREST)
        return points, np.any(points != 0, axis=-1)


def score_indoor(benchmark, sequence, *, prediction, data_root=None):
    root = data_root or Path(load_config(benchmark)["dataset"]["root"])
    reference = RGBDSequence(root / sequence / "gt")
    prediction = Path(prediction)
    if uses_local_chunks(prediction, benchmark):
        pred = PredictionGrid(prediction, reference.get_image_dimensions())
    else:
        pred = RGBDSequence(prediction)
    scores = evaluate_point_grids(reference, pred)
    return {
        "sequence": sequence,
        "accuracy_cm": 100 * scores["accuracy"],
        "completeness_cm": 100 * scores["completeness"],
        "f1_5cm_pct": scores["f1"],
    }

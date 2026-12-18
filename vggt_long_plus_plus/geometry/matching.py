"""Shared SIFT observations for online adaptation and loop verification."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock

import cv2
import numpy as np
from PIL import Image


def _detect_features(image):
    keypoints, descriptors = cv2.SIFT_create().detectAndCompute(image, None)
    points = np.float32([point.pt for point in keypoints]).reshape(-1, 2)
    return points, descriptors


def load_gray_image(frames, frame, image_size):
    """Use the same RGB resize and pixel grid as reconstruction inference."""
    rgb = frames.resize(frame, image_size[::-1], Image.Resampling.LANCZOS)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


class SiftFeatureCache:
    """Bounded, sequence-local features shared by the two CPU workers."""

    def __init__(self, capacity=128):
        self.capacity = capacity
        self._features = OrderedDict()
        self._lock = Lock()

    def get(self, frame_id, image_size, load_gray):
        key = (frame_id, *image_size)
        with self._lock:
            if key in self._features:
                self._features.move_to_end(key)
                return self._features[key]
        features = _detect_features(load_gray())
        with self._lock:
            self._features[key] = features
            self._features.move_to_end(key)
            if len(self._features) > self.capacity:
                self._features.popitem(last=False)
        return features

    def clear(self):
        with self._lock:
            self._features.clear()


def mutual_sift_matches(first, second):
    """Pixel correspondences passing the ratio test in both directions."""
    points_a, descriptors_a = first
    points_b, descriptors_b = second
    if len(points_a) < 2 or len(points_b) < 2:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    matcher = cv2.BFMatcher()
    forward = {
        m.queryIdx: m.trainIdx
        for m, n in matcher.knnMatch(descriptors_a, descriptors_b, k=2)
        if m.distance < 0.75 * n.distance
    }
    backward = {
        m.queryIdx: m.trainIdx
        for m, n in matcher.knnMatch(descriptors_b, descriptors_a, k=2)
        if m.distance < 0.75 * n.distance
    }
    pairs = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    indices = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return points_a[indices[:, 0]], points_b[indices[:, 1]]


def relative_rotation_from_matches(source, target, intrinsic_a, intrinsic_b):
    """Estimate the camera b-to-a rotation from calibrated correspondences."""
    if len(source) < 8:
        return None
    intrinsic_a = np.asarray(intrinsic_a, dtype=np.float64)
    intrinsic_b = np.asarray(intrinsic_b, dtype=np.float64)
    rays = []
    for pixels, intrinsic in ((source, intrinsic_a), (target, intrinsic_b)):
        homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
        normalized = np.linalg.solve(intrinsic, homogeneous.T).T
        rays.append(normalized[:, :2] / normalized[:, 2:])
    first, second = rays
    focal = np.mean(
        [intrinsic_a[0, 0], intrinsic_a[1, 1], intrinsic_b[0, 0], intrinsic_b[1, 1]]
    )
    # A fixed RANSAC stream makes verification independent of worker scheduling.
    cv2.setRNGSeed(42)
    essential, mask = cv2.findEssentialMat(
        first,
        second,
        np.eye(3),
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0 / focal,
        maxIters=3000,
    )
    if essential is None or mask is None:
        return None
    rotation, support = None, -1
    for block in np.split(essential, essential.shape[0] // 3):
        count, estimate, _, _ = cv2.recoverPose(
            block, first, second, np.eye(3), mask=mask.copy()
        )
        if count > support:
            rotation, support = estimate.T, count
    return rotation if support >= 8 else None

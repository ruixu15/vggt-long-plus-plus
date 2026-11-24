"""Shared SIFT observations for online adaptation and loop verification."""

from __future__ import annotations

import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, combinations
from threading import Lock

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class ImageMatchingConfig:
    frame_interval: int = 5
    confidence_threshold_ratio: float = 0.75


@dataclass(frozen=True)
class PreparedImageMatches:
    pairs: tuple[tuple[int, int], ...]
    correspondences: tuple[tuple[int, int, np.ndarray, np.ndarray], ...]
    wall_time_sec: float


def gray_image(image):
    return cv2.cvtColor(
        np.rint(255 * image.permute(1, 2, 0).numpy()).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )


@torch.no_grad()
def _detect_features(image):
    keypoints, descriptors = cv2.SIFT_create().detectAndCompute(image, None)
    points = np.float32([point.pt for point in keypoints]).reshape(-1, 2)
    return points, descriptors


def load_gray_image(path, image_size):
    """Use the same RGB resize and pixel grid as reconstruction inference."""
    height, width = image_size
    with Image.open(path) as source:
        rgb = np.asarray(
            source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        )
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
    """Recover camera b-to-a rotation with calibrated image rays and RANSAC.

    Return the rotation and positive-depth support. Fewer than eight supported
    correspondences leave the relative rotation unverified.
    """
    if len(source) < 8:
        return None, 0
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
        return None, 0
    rotation, support = None, -1
    for block in np.split(essential, essential.shape[0] // 3):
        count, estimate, _, _ = cv2.recoverPose(
            block, first, second, np.eye(3), mask=mask.copy()
        )
        if count > support:
            rotation, support = estimate.T, count
    return (rotation if support >= 8 else None), support


def observation_pairs(
    frame_ids_a, frame_ids_b, config: ImageMatchingConfig = ImageMatchingConfig()
):
    """Observe the shared-frame clique and temporal context, once per image pair."""
    frames = sorted(set(frame_ids_a) | set(frame_ids_b))
    shared = sorted(set(frame_ids_a) & set(frame_ids_b))
    positions = {frame: index for index, frame in enumerate(frames)}
    candidates = (
        (source, frames[index])
        for source in shared
        for index in (
            positions[source] - config.frame_interval,
            positions[source] + config.frame_interval,
        )
        if 0 <= index < len(frames)
    )
    # Canonical unordered identities give each pair one observation, including
    # the larger overlap of a shifted tail window.
    pairs = {}
    for first, second in chain(candidates, combinations(shared, 2)):
        pairs.setdefault(tuple(sorted((first, second))), (first, second))
    return tuple(pairs.values())


class ImageMatcher:
    """Mutual SIFT correspondences for test-time image observations.

    Prepared images stay on the CPU at the reconstruction's input resolution.
    Preparation shares a bounded feature cache with loop verification.
    The update transfers the resulting pixel pairs to the prediction device.
    """

    def __init__(self, device, features):
        self.device = torch.device(device)
        self.features = features

    def match_images(self, gray, pairs):
        """Match endpoints with mutual ratio tests and epipolar verification."""
        if not pairs:
            return []
        frames = sorted(set(chain.from_iterable(pairs)))
        # Feature extraction is independent per image. Keep matching/RANSAC in
        # observation order on the caller thread to preserve its random stream.
        with ThreadPoolExecutor(max_workers=min(4, len(frames))) as executor:
            features = dict(
                zip(
                    frames,
                    executor.map(
                        lambda f: self.features.get(f, gray[f].shape, lambda: gray[f]),
                        frames,
                    ),
                )
            )
        matches = []
        for a, b in pairs:
            source, target = mutual_sift_matches(features[a], features[b])
            if len(source) >= 8:
                _, inliers = cv2.findFundamentalMat(
                    source, target, cv2.FM_RANSAC, 1.0, 0.99
                )
                accepted = (
                    np.zeros(len(source), bool)
                    if inliers is None
                    else inliers[:, 0] > 0
                )
                source, target = source[accepted], target[accepted]
            else:
                source, target = source[:0], target[:0]
            matches.append((a, b, source, target))
        return matches

    @torch.no_grad()
    def prepare(self, prepared_inputs, pairs) -> PreparedImageMatches:
        """Compute image observations on the CPU for a later model update."""
        started = time.perf_counter()
        needed = set(chain.from_iterable(pairs))
        images = {}
        for prepared in prepared_inputs:
            for frame, index in zip(prepared.frame_ids, prepared.inverse, strict=True):
                if frame in needed:
                    images.setdefault(frame, prepared.images[index])
        gray = {frame: gray_image(images[frame]) for frame in sorted(needed)}
        matches = self.match_images(gray, pairs)
        return PreparedImageMatches(
            tuple(pairs), tuple(matches), time.perf_counter() - started
        )

    @torch.no_grad()
    def to_device(self, prepared: PreparedImageMatches):
        correspondences = []
        for first, second, source, target in prepared.correspondences:
            pixels = torch.from_numpy(np.stack((source, target))).to(self.device)
            correspondences.append((first, second, pixels[0], pixels[1]))
        return correspondences

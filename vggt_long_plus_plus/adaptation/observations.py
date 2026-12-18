"""Select and verify image correspondences for the epipolar loss."""

from concurrent.futures import ThreadPoolExecutor
from itertools import chain, combinations

import cv2
import numpy as np
import torch

from vggt_long_plus_plus.geometry.matching import mutual_sift_matches


def gray_image(image):
    return cv2.cvtColor(
        np.rint(255 * image.permute(1, 2, 0).numpy()).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )


def observation_pairs(frame_ids_a, frame_ids_b, interval):
    """Pair shared frames with each other and with frames one interval away."""
    frames = sorted(set(frame_ids_a) | set(frame_ids_b))
    shared = sorted(set(frame_ids_a) & set(frame_ids_b))
    positions = {frame: index for index, frame in enumerate(frames)}
    candidates = (
        (source, frames[index])
        for source in shared
        for index in (positions[source] - interval, positions[source] + interval)
        if 0 <= index < len(frames)
    )
    pairs = {}
    for first, second in chain(candidates, combinations(shared, 2)):
        pairs.setdefault(tuple(sorted((first, second))), (first, second))
    return tuple(pairs.values())


class ImageMatcher:
    """Mutual SIFT matches with epipolar verification."""

    def __init__(self, device, features, interval):
        self.device = device
        self.features = features
        self.interval = interval

    def prepare(self, first, second):
        pairs = observation_pairs(first.frame_ids, second.frame_ids, self.interval)
        frames = sorted(set(chain.from_iterable(pairs)))

        def extract(frame):
            prepared = first if frame in first.positions else second
            image = prepared.images[prepared.positions[frame]]
            return self.features.get(frame, image.shape[-2:], lambda: gray_image(image))

        with ThreadPoolExecutor(max_workers=4) as executor:
            features = dict(zip(frames, executor.map(extract, frames), strict=True))

        matches = []
        for a, b in pairs:
            source, target = mutual_sift_matches(features[a], features[b])
            if len(source) < 8:
                continue
            _, inliers = cv2.findFundamentalMat(
                source, target, cv2.FM_RANSAC, 1.0, 0.99
            )
            if inliers is not None and inliers.any():
                keep = inliers[:, 0] > 0
                matches.append((a, b, np.stack((source[keep], target[keep]), axis=1)))
        return matches

    def to_device(self, matches):
        if not matches:
            return []
        points = [xy for _, _, xy in matches]
        pixels = torch.from_numpy(np.concatenate(points)).to(self.device)
        groups = pixels.split([len(xy) for xy in points])
        return [
            (a, b, *xy.unbind(1)) for (a, b, _), xy in zip(matches, groups, strict=True)
        ]

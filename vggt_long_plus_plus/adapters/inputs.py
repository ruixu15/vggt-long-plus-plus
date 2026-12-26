from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import torch


class FrameEncodingCache:
    def __init__(self):
        self._tokens = {}

    def encode(self, images, encoder, positions, retain_ids):
        """Assemble tokens in model order and retain only the next overlap."""
        size = tuple(images.shape[-2:])
        rows = [None] * len(positions)
        for frame, slot in positions.items():
            rows[slot] = self._tokens.get((frame, size))

        missing = [i for i, row in enumerate(rows) if row is None]
        if len(missing) == len(rows):
            tokens = encoder(images)
        else:
            if missing:
                fresh = encoder(images[missing])
                for i, row in zip(missing, fresh.unbind(), strict=True):
                    rows[i] = row
            tokens = torch.stack(rows)

        self._tokens.clear()
        if retain_ids:
            # Store the overlap independently of the full token batch.
            overlap = torch.stack([tokens[positions[f]] for f in retain_ids])
            self._tokens = {
                (f, size): row
                for f, row in zip(retain_ids, overlap.unbind(), strict=True)
            }
        return tokens


@dataclass(frozen=True)
class PreparedInference:
    frame_ids: tuple[int, ...]
    anchor_frame_id: int
    inverse: tuple[int, ...]
    images: torch.Tensor
    cache: FrameEncodingCache | None = None
    retain_ids: tuple[int, ...] = ()
    owned_ids: tuple[int, ...] = ()
    kind: Literal["local", "keyframe", "loop"] = "local"

    @cached_property
    def positions(self):
        return dict(zip(self.frame_ids, self.inverse, strict=True))

    @torch.no_grad()
    def encode(self, images, encoder):
        if self.cache is None:
            return encoder(images)
        return self.cache.encode(images, encoder, self.positions, self.retain_ids)


def resize_image_batch(images, target_width: int, patch_size: int = 14):
    """Resize images to a patch-aligned grid."""
    height, width = images.shape[-2:]
    target_width = max(patch_size, round(target_width / patch_size) * patch_size)
    target_height = max(
        patch_size, round(height * target_width / width / patch_size) * patch_size
    )
    if (height, width) == (target_height, target_width):
        return images
    import torch.nn.functional as functional

    return functional.interpolate(
        images,
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def patch_grid(width, height, image_width, patch_size, pixel_limit=255_000):
    if image_width == -1:
        scale = math.sqrt(pixel_limit / (width * height))
        scaled_width, scaled_height = width * scale, height * scale
    else:
        scaled_width, scaled_height = image_width, height * image_width / width
    w = max(1, round(scaled_width / patch_size))
    h = max(1, round(scaled_height / patch_size))
    while w * h * patch_size**2 > pixel_limit:
        if w > 1 and (h == 1 or w / h > scaled_width / scaled_height):
            w -= 1
        else:
            h -= 1
    return w * patch_size, h * patch_size


def input_order(frame_ids, anchor, mode, seed):
    if mode == "anchor":
        index = frame_ids.index(anchor)
        order = [index, *range(index), *range(index + 1, len(frame_ids))]
    elif mode == "random_shuffle":
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, len(frame_ids), *frame_ids])
        )
        order = rng.permutation(len(frame_ids)).tolist()
    else:
        raise ValueError("frame_order_mode must be 'anchor' or 'random_shuffle'")
    return order, tuple(np.argsort(order).tolist())

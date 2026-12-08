from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .anchor_permutation import anchor_permutation, permute_items


@dataclass(frozen=True)
class PreparedInference:
    frame_ids: tuple[int, ...]
    anchor_frame_id: int
    inverse: tuple[int, ...]
    images: object


def resize_image_batch(images, target_width: int, patch_size: int = 14):
    """Resize the already-preprocessed crop to a patch-aligned image grid."""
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


def prepare_inference(
    image_provider,
    frame_ids: list[int],
    images,
    anchor_frame_id: int,
    image_loader,
    device,
    *,
    frame_order_mode: str = "anchor",
    rng=None,
) -> PreparedInference:
    inverse, paths = ordered_input(
        image_provider,
        frame_ids,
        images,
        anchor_frame_id,
        frame_order_mode=frame_order_mode,
        rng=rng,
    )
    tensor = image_loader(paths)
    if device.type == "cuda" and not tensor.is_pinned():
        tensor = tensor.pin_memory()
    return PreparedInference(tuple(frame_ids), anchor_frame_id, tuple(inverse), tensor)


def ordered_input(
    image_provider,
    frame_ids: list[int],
    images,
    anchor_frame_id: int,
    *,
    frame_order_mode: str = "anchor",
    rng=None,
):
    frame_order_mode = str(frame_order_mode).lower()
    if frame_order_mode == "anchor":
        permutation, inverse = anchor_permutation(frame_ids, anchor_frame_id)
    elif frame_order_mode == "random_shuffle":
        generator = np.random.default_rng() if rng is None else rng
        permutation = generator.permutation(len(frame_ids)).tolist()
        inverse = [0] * len(frame_ids)
        for shuffled_index, original_index in enumerate(permutation):
            inverse[original_index] = shuffled_index
    else:
        raise ValueError("frame_order_mode must be 'anchor' or 'random_shuffle'")
    paths = image_provider.image_paths_for(frame_ids) if images is None else images
    return inverse, permute_items(paths, permutation)


def restore_tensor(value, inverse: list[int], *, batched: bool = False):
    array = value.detach().float().cpu().numpy()
    if batched:
        array = array[0]
    return permute_items(array, inverse)


def by_frame(frame_ids: list[int], values):
    return dict(zip(frame_ids, values, strict=True))


def start_inference_timer(device) -> float:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def finish_inference_timer(device, started: float) -> float:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - started

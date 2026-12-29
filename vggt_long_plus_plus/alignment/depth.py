"""Shared-grid layer observations for auxiliary reconstructions."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import zoom

from vggt_long_plus_plus.geometry.depth_alignment import (
    RegionalContext,
    shared_depth_edges,
)


class LocalObservations:
    """Reuse depth, confidence and region reads within one backend task."""

    def __init__(self, store):
        self.store = store
        self.fields = {}
        self.layers = {}

    def load_field(self, chunk_id, field, frame_ids):
        if field not in {"depth", "depth_confidence"}:
            return self.store.load_field(chunk_id, field, frame_ids)
        values = self.fields.setdefault((chunk_id, field), {})
        missing = [frame for frame in frame_ids if frame not in values]
        if missing:
            values.update(self.store.load_field(chunk_id, field, missing))
        return {frame: values[frame] for frame in frame_ids}

    def load_depth_layers(self, chunk_id, frame_ids):
        values = self.layers.setdefault(chunk_id, {})
        missing = [frame for frame in frame_ids if frame not in values]
        if missing:
            values.update(self.store.load_depth_layers(chunk_id, missing))
        return {frame: values[frame] for frame in frame_ids}


def resize_frame_map(array, image_size, *, order=1):
    """Match pixel centers and use nearest neighbors for layer IDs."""
    if array.shape == image_size:
        return array
    height, width = image_size
    return zoom(
        array,
        (height / array.shape[0], width / array.shape[1]),
        order=order,
        mode="nearest",
        grid_mode=True,
    )


def resize_maps(values, image_size):
    return {
        frame: resize_frame_map(value, image_size) for frame, value in values.items()
    }


def resize_layer_depth(depth, layers, image_size):
    if depth.shape == image_size:
        return depth
    # Normalize by the interpolation mass of valid neighbors.
    valid = layers.labels > 0
    mass = resize_frame_map(valid.astype(np.float32), image_size)
    total = resize_frame_map(np.where(valid, depth, 0), image_size)
    return np.divide(total, mass, out=np.full_like(total, np.nan), where=mass > 0)


def local_depth_edges(
    store, chunk_id, source, output, frame_pairs, *, confidence_threshold_ratio
):
    """Match each prediction occurrence to an immutable local observation."""
    frame_ids = sorted({target for _, target in frame_pairs})
    local = store.load_depth_layers(chunk_id, frame_ids)
    depth = {
        frame: resize_layer_depth(value, local[frame], output.image_size)
        for frame, value in store.load_field(chunk_id, "depth", frame_ids).items()
    }
    # Preserve original IDs, including gaps left by layers lost during resizing.
    local = RegionalContext(
        ("local", chunk_id),
        {
            frame: replace(
                item, labels=resize_frame_map(item.labels, output.image_size, order=0)
            )
            for frame, item in local.items()
        },
        (),
        (),
    )
    confidence = None
    if confidence_threshold_ratio is not None:
        values = store.load_field(chunk_id, "depth_confidence", frame_ids)
        confidence = output.depth_confidence, resize_maps(values, output.image_size)
    yield from shared_depth_edges(
        source,
        local,
        output.depth,
        depth,
        confidence,
        frame_pairs=frame_pairs,
        confidence_threshold_ratio=confidence_threshold_ratio,
    )

"""Reuse frozen image tokens across adjacent local windows."""

from __future__ import annotations


class FrameEncodingCache:
    """The previous local window's image tokens, in encoder coordinates.

    The frozen encoder acts on each image independently, so its tokens remain
    valid across LoRA updates. The decoder recomputes the window context.
    Retaining one window covers shared images and bounds the cache size.
    """

    def __init__(self):
        self._tokens = {}

    def encode(self, frame_ids, images, encode_images):
        import torch

        size = tuple(images.shape[-2:])
        keys = [(frame_id, size) for frame_id in frame_ids]
        missing = [index for index, key in enumerate(keys) if key not in self._tokens]
        if missing:
            fresh = encode_images(images[missing])
            self._tokens.update(
                (keys[index], fresh[row]) for row, index in enumerate(missing)
            )
        # Give the current window its own storage and release previous batches.
        tokens = torch.stack([self._tokens[key] for key in keys])
        self._tokens = dict(zip(keys, tokens.unbind(0)))
        return tokens, {
            "new_frames": len(missing),
            "cached_frames": len(keys) - len(missing),
        }

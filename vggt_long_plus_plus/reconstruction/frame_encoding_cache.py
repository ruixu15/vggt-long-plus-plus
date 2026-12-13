"""Reuse frozen encoder tokens between successive windows of one stream."""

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
            # Copy the overlap so no view pins a full window on the GPU.
            overlap = torch.stack([tokens[positions[f]] for f in retain_ids])
            self._tokens = {
                (f, size): row
                for f, row in zip(retain_ids, overlap.unbind(), strict=True)
            }
        return tokens

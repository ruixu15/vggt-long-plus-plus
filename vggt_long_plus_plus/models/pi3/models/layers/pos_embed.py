# Copyright (C) 2022-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).


import torch


class PyTorchRoPE2D(torch.nn.Module):
    def __init__(self, freq=100.0, F0=1.0):
        super().__init__()
        self.base = freq
        self.F0 = F0
        self.cache = {}

    def get_frequencies(self, D, device):
        if (D, device) not in self.cache:
            self.cache[D, device] = 1.0 / (
                self.base ** (torch.arange(0, D, 2).float().to(device) / D)
            )
        return self.cache[D, device]

    @staticmethod
    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, tokens, positions):
        """
        input:
            * tokens: batch_size x nheads x ntokens x dim
            * positions: batch_size x ntokens x 2 (y and x position of each token)
        output:
            * tokens after appplying RoPE2D (batch_size x nheads x ntokens x dim)
        """
        assert tokens.size(3) % 4 == 0, (
            "number of dimensions should be a multiple of four"
        )
        D = tokens.size(3) // 2
        assert positions.ndim == 3 and positions.shape[-1] == 2  # Batch, Seq, 2
        # Compute only requested phases on the device. Reading positions.max()
        # as a Python integer synchronized every query/key in every decoder block.
        frequency = self.get_frequencies(D, tokens.device)
        phase_dtype = (
            torch.get_autocast_dtype(tokens.device.type)
            if tokens.is_cuda and torch.is_autocast_enabled("cuda")
            else frequency.dtype
        )
        # CUDA autocasts the original einsum before multiplying; CPU does not.
        angles = (positions[..., None].to(phase_dtype) * frequency.to(phase_dtype)).to(
            tokens.dtype
        )
        angles = torch.cat((angles, angles), dim=-1)
        cosine = angles.cos().flatten(-2)
        sine = angles.sin().flatten(-2)
        if tokens.is_cuda:
            from .rotary_kernel import rotary_products

            return rotary_products(tokens, cosine, sine)
        rotated = self.rotate_half(tokens.unflatten(-1, (2, D))).flatten(-2)
        return tokens * cosine[:, None] + rotated * sine[:, None]


# patch embedding
class PositionGetter:
    """return positions of patches"""

    def __init__(self):
        self.cache_positions = {}

    def __call__(self, b, h, w, device):
        if (h, w, device) not in self.cache_positions:
            x = torch.arange(w, device=device)
            y = torch.arange(h, device=device)
            self.cache_positions[h, w, device] = torch.cartesian_prod(y, x)  # (h, w, 2)
        pos = (
            self.cache_positions[h, w, device]
            .view(1, h * w, 2)
            .expand(b, -1, 2)
            .clone()
        )
        return pos

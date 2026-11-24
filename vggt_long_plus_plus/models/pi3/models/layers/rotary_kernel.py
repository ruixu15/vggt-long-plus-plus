"""Fused rotary products with the same per-operation rounding as PyTorch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    values,
    cosine,
    sine,
    output,
    count: tl.constexpr,
    heads: tl.constexpr,
    tokens: tl.constexpr,
    width: tl.constexpr,
    stride_b: tl.constexpr,
    stride_h: tl.constexpr,
    stride_n: tl.constexpr,
    stride_d: tl.constexpr,
    backward: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    d = index % width
    n = index // width % tokens
    h = index // (width * tokens) % heads
    b = index // (width * tokens * heads)
    first = d % (width // 2) < width // 4
    partner = tl.where(first, d + width // 4, d - width // 4)
    base = b * stride_b + h * stride_h + n * stride_n
    mask = index < count
    dtype = values.dtype.element_ty
    compute = tl.float64 if dtype == tl.float64 else tl.float32
    value = tl.load(values + base + d * stride_d, mask, 0).to(compute)
    other = tl.load(values + base + partner * stride_d, mask, 0).to(compute)
    phase = (b * tokens + n) * width + d
    cos = tl.load(cosine + phase, mask, 0).to(compute)
    sin = tl.load(sine + phase, mask, 0).to(compute)
    # Eager PyTorch rounds both products before adding, including in backward.
    main = (value * cos).to(dtype).to(compute)
    cross = (other * sin).to(dtype).to(compute)
    negative = first != backward
    result = main + tl.where(negative, -cross, cross)
    tl.store(output + index, result, mask)


def _apply(values, cosine, sine, backward):
    output = torch.empty(values.shape, dtype=values.dtype, device=values.device)
    batch, heads, tokens, width = values.shape
    count = batch * heads * tokens * width
    with torch.cuda.device(values.device):
        _rotate[(triton.cdiv(count, 512),)](
            values,
            cosine,
            sine,
            output,
            count,
            heads,
            tokens,
            width,
            *values.stride(),
            backward,
            512,
            enable_fp_fusion=False,
        )
    return output


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, cosine, sine):
        ctx.save_for_backward(cosine, sine)
        return _apply(values, cosine, sine, False)

    @staticmethod
    def backward(ctx, gradient):
        cosine, sine = ctx.saved_tensors
        return _apply(gradient, cosine, sine, True), None, None


def rotary_products(values, cosine, sine):
    return _Rotary.apply(values, cosine, sine)

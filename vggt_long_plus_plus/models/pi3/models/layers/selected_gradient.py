"""Checkpoint a frozen, frame-independent decoder on observed frames only."""

import torch


class _SelectedFrameBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, position, indices, decoder):
        ctx.decoder = decoder
        ctx.input_shape = hidden.shape
        ctx.device_type = hidden.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(ctx.device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(ctx.device_type)
        ctx.save_for_backward(
            hidden.index_select(0, indices),
            position.index_select(0, indices),
            indices,
        )
        # Preserve the original forward batch and its floating-point outputs.
        return decoder(hidden, xpos=position)

    @staticmethod
    def backward(ctx, output_gradient):
        hidden, position, indices = ctx.saved_tensors
        with (
            torch.enable_grad(),
            torch.autocast(
                ctx.device_type,
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            ),
        ):
            hidden = hidden.detach().requires_grad_(True)
            output = ctx.decoder(hidden, xpos=position)
            (gradient,) = torch.autograd.grad(
                output, hidden, output_gradient.index_select(0, indices)
            )
        full_gradient = gradient.new_zeros(ctx.input_shape)
        full_gradient.index_copy_(0, indices, gradient)
        return full_gradient, None, None, None


def decode_selected_frames(decoder, hidden, position, indices=None):
    """Keep all predictions; compute first-order input gradients on ``indices``.

    The decoder must be frozen and independent across its leading frame axis.
    The caller's loss must use only the selected outputs. Global attention is
    outside this boundary and retains gradients through every context frame.
    """
    if indices is None or not torch.is_grad_enabled():
        return decoder(hidden, xpos=position)
    return _SelectedFrameBackward.apply(hidden, position, indices, decoder)

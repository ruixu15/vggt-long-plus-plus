"""Image motion constraints with point depth eliminated from the residual."""

from __future__ import annotations

import torch
from torch.nn import functional
from torch.nn.utils.rnn import pad_sequence

from vggt_long_plus_plus.reconstruction.relative_motion import huber


def _skew(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
        *vector.shape[:-1], 3, 3
    )


def sampson_residual(
    intrinsic_a,
    intrinsic_b,
    pose_a,
    pose_b,
    pixels_a,
    pixels_b,
    *,
    image_size,
    scene_scale,
    motion_threshold,
):
    """Symmetric first-order image displacement, in image-diagonal units.

    Both epipolar-line gradients normalize the signed residual. Exchanging
    the two images preserves its robust loss and camera-parameter gradients.

    Poses are camera-to-world. A detached baseline/depth ratio suppresses the
    undefined epipolar observation at coincident cameras. It is invariant to
    each reconstruction's global Sim(3). Poses and intrinsics define the residual.
    """
    height, width = image_size
    diagonal = (height**2 + width**2) ** 0.5
    image_frame = intrinsic_a.new_tensor(
        [
            [1 / diagonal, 0, -0.5 * width / diagonal],
            [0, 1 / diagonal, -0.5 * height / diagonal],
            [0, 0, 1],
        ]
    )
    intrinsic_a = image_frame @ intrinsic_a
    intrinsic_b = image_frame @ intrinsic_b
    source = functional.pad(pixels_a, (0, 1), value=1) @ image_frame.T
    target = functional.pad(pixels_b, (0, 1), value=1) @ image_frame.T
    rotation_b = pose_b[..., :3, :3].mT
    rotation = rotation_b @ pose_a[..., :3, :3]
    translation = (rotation_b @ (pose_a[..., :3, 3] - pose_b[..., :3, 3])[..., None])[
        ..., 0
    ] / scene_scale.detach()
    fundamental = (
        torch.linalg.inv_ex(intrinsic_b).inverse.mT
        @ _skew(translation)
        @ rotation
        @ torch.linalg.inv_ex(intrinsic_a).inverse
    )
    line_b, line_a = source @ fundamental.mT, target @ fundamental
    numerator = (target * line_b).sum(-1)
    denominator = torch.linalg.vector_norm(
        torch.cat((line_b[..., :2], line_a[..., :2]), dim=-1), dim=-1
    )
    residual = numerator / denominator.clamp_min(torch.finfo(numerator.dtype).eps)
    baseline_squared = translation.detach().square().sum(-1)
    reliability = baseline_squared / (baseline_squared + motion_threshold**2).clamp_min(
        torch.finfo(baseline_squared.dtype).tiny
    )
    return residual, reliability


def _sample(image, pixels, frame_indices):
    """Gather the four bilinear neighbors directly from each matched frame."""
    height, width = image.shape[-2:]
    lower = pixels.floor().long()
    x, y = lower.unbind(-1)
    dx, dy = (pixels - lower).unbind(-1)
    right, bottom = (x + 1).clamp_max(width - 1), (y + 1).clamp_max(height - 1)
    flat = image.flatten()
    offset = frame_indices[:, None] * (height * width)
    return (1 - dy) * (
        (1 - dx) * flat[offset + y * width + x] + dx * flat[offset + y * width + right]
    ) + dy * (
        (1 - dx) * flat[offset + bottom * width + x]
        + dx * flat[offset + bottom * width + right]
    )


def _context_epipolar_terms(
    prediction,
    correspondences,
    *,
    pixel_delta=1.0,
    motion_threshold=0.01,
    confidence_threshold_ratio=None,
):
    """Per-edge pixel means and support counts in one reconstruction gauge."""
    poses = prediction["camera_poses"][0].float()
    height, width = prediction["image_size"]
    scene_scale = prediction["depth_units"].nanquantile(0.5, dim=1)[0]
    first, second, sources, targets = zip(*correspondences, strict=True)
    frames = sorted(set(first) | set(second))
    prediction_positions = {
        frame: index for index, frame in enumerate(prediction["frame_ids"])
    }
    selected = torch.tensor(
        [prediction_positions[frame] for frame in frames], device=poses.device
    )
    positions = {frame: index for index, frame in enumerate(frames)}
    poses = poses[selected]
    intrinsics = prediction["intrinsics"][0, selected].float()
    i = torch.tensor([positions[frame] for frame in first], device=poses.device)
    j = torch.tensor([positions[frame] for frame in second], device=poses.device)
    source = pad_sequence(sources, batch_first=True)
    target = pad_sequence(targets, batch_first=True)
    lengths = torch.tensor([len(points) for points in sources], device=poses.device)
    accepted = torch.arange(source.shape[1], device=poses.device) < lengths[:, None]
    error, reliability = sampson_residual(
        intrinsics[i],
        intrinsics[j],
        poses[i],
        poses[j],
        source,
        target,
        image_size=(height, width),
        scene_scale=scene_scale,
        motion_threshold=motion_threshold,
    )
    if confidence_threshold_ratio is not None:
        # Only observed frames need a full-image confidence median.
        confidence = prediction["point_confidence"][0, selected].detach().float()
        medians = confidence.flatten(1).quantile(0.5, dim=-1)
        threshold = confidence_threshold_ratio * torch.minimum(medians[i], medians[j])
        accepted &= (_sample(confidence, source, i) > threshold[:, None]) & (
            _sample(confidence, target, j) > threshold[:, None]
        )
    # Masked reductions keep counts on the GPU; boolean indexing would force
    # a synchronization per edge to discover a dynamically sized tensor.
    terms = reliability[:, None] * huber(
        error, pixel_delta / (height**2 + width**2) ** 0.5
    )
    count = accepted.sum(dim=1).to(terms.dtype)
    loss = (terms * accepted).sum(dim=1) / count.clamp_min(1)
    return loss, count


def image_epipolar_loss(predictions, correspondences, **options):
    """Average pixels per edge, contexts per image pair, then observed image pairs.

    Shared image pairs constrain both predictions with one total edge weight.
    Empty contexts and edges contribute neither a residual nor a denominator.
    Baseline reliability stays in the numerator so weak motion remains weak.
    """
    zero = predictions[0]["camera_poses"].float().reshape(-1)[:0].sum()
    matches = [match for match in correspondences if len(match[2])]
    if not matches:
        return zero
    totals = zero.expand(len(matches))
    chunks = zero.detach().new_zeros(len(matches))
    for prediction in predictions:
        frames = set(prediction["frame_ids"])
        indices = [
            i for i, (a, b, _, _) in enumerate(matches) if a in frames and b in frames
        ]
        if not indices:
            continue
        selected = [matches[i] for i in indices]
        loss, support = _context_epipolar_terms(prediction, selected, **options)
        index = torch.tensor(indices, device=totals.device)
        totals = totals.index_add(0, index, loss)
        chunks.index_add_(0, index, (support > 0).to(chunks.dtype))
    edges = (chunks > 0).sum().to(totals.dtype)
    return (totals / chunks.clamp_min(1)).sum() / edges.clamp_min(1)

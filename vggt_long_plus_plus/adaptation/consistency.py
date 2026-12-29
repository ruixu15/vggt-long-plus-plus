"""Cross-context pose and calibration consistency."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

from .relative_motion import huber, relative_pose


@dataclass(frozen=True)
class CameraPrediction:
    """Camera estimates with detached depth statistics and confidence."""

    positions: dict[int, int]
    image_size: tuple[int, int]
    camera_poses: torch.Tensor
    intrinsics: torch.Tensor
    depth_units: torch.Tensor
    confidence: torch.Tensor


def prediction_depth(depth):
    """Return each frame's median positive depth, detached from the graph."""
    depth = depth.detach().float()
    valid = torch.isfinite(depth) & (depth > 0.0)
    depth = torch.where(valid, depth, torch.nan).flatten(2)
    return depth.nanquantile(0.5, dim=-1)


def rotation_angle(rotation_a, rotation_b):
    rotation_error = rotation_a.transpose(-1, -2) @ rotation_b
    cosine = (rotation_error.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0
    sine = 0.5 * torch.linalg.vector_norm(
        torch.stack(
            (
                rotation_error[..., 2, 1] - rotation_error[..., 1, 2],
                rotation_error[..., 0, 2] - rotation_error[..., 2, 0],
                rotation_error[..., 1, 0] - rotation_error[..., 0, 1],
            ),
            dim=-1,
        ),
        dim=-1,
    )
    return torch.atan2(sine, cosine).mean()


def direction_loss(translation_a, translation_b, motion_threshold, epsilon):
    norm_a = torch.linalg.vector_norm(translation_a.detach(), dim=-1)
    norm_b = torch.linalg.vector_norm(translation_b.detach(), dim=-1)
    tau = max(motion_threshold, epsilon)
    gate = (
        norm_a.square()
        / (norm_a.square() + tau**2)
        * norm_b.square()
        / (norm_b.square() + tau**2)
    )
    cosine_translation = functional.cosine_similarity(
        translation_a, translation_b, dim=-1, eps=epsilon
    ).clamp(-1.0, 1.0)
    return (gate * (1.0 - cosine_translation)).mean()


def metric_translation(a, b, depth_a, depth_b, motion_threshold, epsilon):
    """Compare metric baselines when both contexts observe parallax."""

    def confidence(t, depth):
        energy = t.detach().square().sum(-1)
        return energy / (energy + (motion_threshold * depth).square()).clamp_min(
            epsilon**2
        )

    weight = confidence(a, depth_a) * confidence(b, depth_b)
    energy = (a.square() + b.square()).sum(-1)
    residual = (a - b).square().sum(-1)
    return (weight * residual / energy.clamp_min(epsilon**2)).mean()


def ray_features(k, height, width):
    """Mean and per-axis standard deviation of pinhole rays at unit depth."""
    size = k.new_tensor((width, height))
    focal = k[..., :2, :2].diagonal(dim1=-2, dim2=-1)
    mean = ((size - 1) / 2 - k[..., :2, 2]) / focal
    spread = ((size.square() - 1) / 12).sqrt() / focal
    return torch.cat((mean, spread), dim=-1)


def ray_huber(residual, delta):
    """Apply Huber to each frame's RMS ray displacement at unit depth."""
    squared = residual.square().sum(-1)
    radius = squared.clamp_min(delta**2).sqrt()
    return torch.where(squared <= delta**2, squared, delta * (2 * radius - delta))


def intrinsic_features(intrinsics, height: int, width: int):
    return torch.stack(
        (
            torch.log(intrinsics[..., 0, 0] / width),
            torch.log(intrinsics[..., 1, 1] / height),
            intrinsics[..., 0, 2] / width,
            intrinsics[..., 1, 2] / height,
        ),
        dim=-1,
    )


def consistency_loss(
    a: CameraPrediction, b: CameraPrediction, overlap, config, *, metric
):
    """Align relative motion and calibration across both views of each shared frame."""
    i = [a.positions[f] for f in overlap]
    j = [b.positions[f] for f in overlap]
    first, second = torch.triu_indices(
        len(overlap), len(overlap), offset=1, device=a.camera_poses.device
    )
    ra, ta = relative_pose(a.camera_poses[:, i], first, second, metric=metric)
    rb, tb = relative_pose(b.camera_poses[:, j], first, second, metric=metric)
    depth_a = a.depth_units[:, i].nanquantile(0.5, dim=1, keepdim=True)
    depth_b = b.depth_units[:, j].nanquantile(0.5, dim=1, keepdim=True)
    threshold = float(config["translation_motion_threshold"])
    epsilon = float(config["epsilon"])
    if metric:
        translation = metric_translation(ta, tb, depth_a, depth_b, threshold, epsilon)
    else:
        translation = direction_loss(
            ta / depth_a[..., None], tb / depth_b[..., None], threshold, epsilon
        )
    loss = float(config["lambda_rotation"]) * rotation_angle(ra, rb)
    loss = loss + float(config["lambda_translation"]) * translation

    weight = float(config["lambda_intrinsic"])
    if not weight:
        return loss
    delta = float(config["intrinsic_huber_delta"])
    use_rays = config["use_ray_loss"]
    features = ray_features if use_rays else intrinsic_features
    residual = features(a.intrinsics[:, i], *a.image_size) - features(
        b.intrinsics[:, j], *b.image_size
    )
    if use_rays:
        calibration = ray_huber(residual, delta).mean()
    else:
        fx, fy, cx, cy = huber(residual, delta).mean(dim=(0, 1)).unbind()
        calibration = float(config["lambda_f"]) * (fx + fy) + float(
            config["lambda_c"]
        ) * (cx + cy)
    return loss + weight * calibration

"""Cross-context pose and calibration consistency."""

from __future__ import annotations

from vggt_long_plus_plus.reconstruction.relative_motion import huber, relative_pose


def frame_indices(frame_ids, overlap):
    positions = {frame_id: index for index, frame_id in enumerate(frame_ids)}
    return [positions[frame_id] for frame_id in overlap]


def prediction_depth(local_points):
    """Compact, detached depth statistics shared by both online adaptation objectives."""
    import torch

    depth = local_points[..., 2].detach().float()
    valid = torch.isfinite(depth) & (depth > 0.0)
    depth = torch.where(valid, depth, torch.nan).flatten(2)
    return {
        "depth_units": depth.nanquantile(0.5, dim=-1),
        "image_size": tuple(local_points.shape[-3:-1]),
    }


def pose_consistency(
    poses_a,
    poses_b,
    scene_scale_a,
    scene_scale_b,
    motion_threshold: float,
    epsilon: float,
):
    import torch
    import torch.nn.functional as functional

    rotation_a, translation_a = relative_pose(poses_a)
    rotation_b, translation_b = relative_pose(poses_b)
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
    rotation_loss = torch.atan2(sine, cosine).mean()

    # Per-context depth units preserve independent Sim(3) gauge invariance.
    translation_a = translation_a / scene_scale_a.detach().reshape(-1, 1, 1)
    translation_b = translation_b / scene_scale_b.detach().reshape(-1, 1, 1)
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
    translation_loss = (gate * (1.0 - cosine_translation)).mean()
    return rotation_loss, translation_loss


def intrinsic_features(intrinsics, height: int, width: int):
    import torch

    return torch.stack(
        (
            torch.log(intrinsics[..., 0, 0] / width),
            torch.log(intrinsics[..., 1, 1] / height),
            intrinsics[..., 0, 2] / width,
            intrinsics[..., 1, 2] / height,
        ),
        dim=-1,
    )


def consistency_loss(prediction_a, prediction_b, overlap, loss_config):
    """Gauge-invariant shared-frame residuals under two current chunks."""
    frame_ids_a = prediction_a["frame_ids"]
    frame_ids_b = prediction_b["frame_ids"]
    indices_a = frame_indices(frame_ids_a, overlap)
    indices_b = frame_indices(frame_ids_b, overlap)

    poses_a = prediction_a["camera_poses"][:, indices_a]
    poses_b = prediction_b["camera_poses"][:, indices_b]
    intrinsics_a = prediction_a["intrinsics"][:, indices_a]
    intrinsics_b = prediction_b["intrinsics"][:, indices_b]
    scene_scale_a = prediction_a["depth_units"][:, indices_a].nanquantile(0.5, dim=1)
    scene_scale_b = prediction_b["depth_units"][:, indices_b].nanquantile(0.5, dim=1)
    epsilon = float(loss_config.get("epsilon", 1.0e-6))
    motion_threshold = float(loss_config.get("translation_motion_threshold", 0.02))
    rotation_loss, translation_loss = pose_consistency(
        poses_a,
        poses_b,
        scene_scale_a,
        scene_scale_b,
        motion_threshold,
        epsilon,
    )
    features_a = intrinsic_features(intrinsics_a, *prediction_a["image_size"])
    features_b = intrinsic_features(intrinsics_b, *prediction_b["image_size"])
    intrinsic_delta = float(loss_config.get("intrinsic_huber_delta", 0.05))
    intrinsic_components = huber(features_a - features_b, intrinsic_delta).mean(
        dim=(0, 1)
    )
    loss_fx, loss_fy, loss_cx, loss_cy = intrinsic_components.unbind()
    lambda_rotation = float(loss_config.get("lambda_rotation", 1.0))
    lambda_translation = float(loss_config.get("lambda_translation", 0.1))
    lambda_f = float(loss_config.get("lambda_f", 1.0))
    lambda_c = float(loss_config.get("lambda_c", 1.0))
    lambda_intrinsic = float(loss_config.get("lambda_intrinsic", 0.25))
    intrinsic_loss = lambda_f * (loss_fx + loss_fy) + lambda_c * (loss_cx + loss_cy)
    return (
        lambda_rotation * rotation_loss
        + lambda_translation * translation_loss
        + lambda_intrinsic * intrinsic_loss
    )

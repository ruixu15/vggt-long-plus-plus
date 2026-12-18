import torch


def huber(value, delta: float):
    absolute = value.abs()
    return torch.where(
        absolute <= delta,
        0.5 * value.square() / delta,
        absolute - 0.5 * delta,
    )


def grouped_translation(poses):
    """All directed baselines in local cameras, scaled to RMS length."""
    rotation, center = poses[..., :3, :3], poses[..., :3, 3]
    delta = center[:, None] - center[:, :, None]
    count = poses.shape[1] * (poses.shape[1] - 1)
    return (delta @ rotation).flatten(1).unsqueeze(1) / count**0.5


def relative_pose(poses, first, second, *, metric):
    """Relative rotations and shared camera baselines in local coordinates."""
    inverse_rotation = poses[:, first, :3, :3].transpose(-1, -2)
    rotation = inverse_rotation @ poses[:, second, :3, :3]
    if metric:
        return rotation, grouped_translation(poses)
    translation = (
        inverse_rotation
        @ (poses[:, second, :3, 3] - poses[:, first, :3, 3]).unsqueeze(-1)
    ).squeeze(-1)
    return rotation, translation

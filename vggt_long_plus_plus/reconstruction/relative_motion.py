def huber(value, delta: float):
    import torch

    absolute = value.abs()
    return torch.where(
        absolute <= delta,
        0.5 * value.square() / delta,
        absolute - 0.5 * delta,
    )


def relative_pose(poses):
    """All shared-frame baselines in each pair's first camera coordinates."""
    import torch

    first, second = torch.triu_indices(
        poses.shape[1], poses.shape[1], offset=1, device=poses.device
    )
    inverse_rotation = poses[:, first, :3, :3].transpose(-1, -2)
    rotation = inverse_rotation @ poses[:, second, :3, :3]
    translation = (
        inverse_rotation
        @ (poses[:, second, :3, 3] - poses[:, first, :3, 3]).unsqueeze(-1)
    ).squeeze(-1)
    return rotation, translation

import numpy as np

from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.sim3 import Sim3


def scaled_window_transforms(
    windows, local_log_scales, local_pose_loader, *, registrations=None
):
    """Register immutable shared-camera predictions in the current scale gauge."""
    raw_window_transforms = {0: Sim3.identity()}
    for previous, current in zip(windows[:-1], windows[1:], strict=True):
        pair = (previous.chunk_id, current.chunk_id)
        relative_scale = float(
            np.exp(
                local_log_scales[current.chunk_id] - local_log_scales[previous.chunk_id]
            )
        )
        registration = registrations.get(pair) if registrations is not None else None
        if registration is None or registration.scale != relative_scale:
            shared = sorted(set(previous.frame_ids).intersection(current.frame_ids))
            previous_local = local_pose_loader(previous.chunk_id, shared)
            current_local = local_pose_loader(current.chunk_id, shared)
            registration = camera_registration(
                [current_local[frame_id] for frame_id in shared],
                [previous_local[frame_id] for frame_id in shared],
                relative_scale,
                previous=registration,
            )
            if registrations is not None:
                registrations[pair] = registration
        raw_window_transforms[current.chunk_id] = raw_window_transforms[
            previous.chunk_id
        ].compose(registration)

    first_local = Sim3.from_matrix(local_pose_loader(0, [0])[0])
    gauge = raw_window_transforms[0].compose(first_local).inverse()
    return {
        chunk_id: gauge.compose(transform)
        for chunk_id, transform in raw_window_transforms.items()
    }

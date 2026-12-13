from itertools import pairwise

import numpy as np

from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.sim3 import Sim3


def scaled_window_transforms(
    windows, local_log_scales, local_pose_loader, *, registrations=None
):
    """Anchor the first camera and chain registrations at the solved window scales."""
    first_pose = Sim3.from_matrix(local_pose_loader(0, [0])[0])
    first_scale = float(np.exp(local_log_scales[0]))
    transforms = {0: first_pose.inverse().rescaled(first_scale)}
    for previous, current in pairwise(windows):
        a, b = previous.chunk_id, current.chunk_id
        relative_scale = float(np.exp(local_log_scales[b] - local_log_scales[a]))
        registration = registrations.get((a, b)) if registrations is not None else None
        if registration is None or registration.scale != relative_scale:
            shared = sorted(set(previous.frame_ids).intersection(current.frame_ids))
            previous_local = local_pose_loader(a, shared)
            current_local = local_pose_loader(b, shared)
            registration = camera_registration(
                [current_local[frame_id] for frame_id in shared],
                [previous_local[frame_id] for frame_id in shared],
                relative_scale,
                previous=registration,
            )
            if registrations is not None:
                registrations[a, b] = registration
        transforms[b] = transforms[a].compose(registration)
    return transforms

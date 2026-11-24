from __future__ import annotations

import numpy as np


def trajectory_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
) -> dict[str, float]:
    """ATE and delta-1 RPE, evaluated with evo."""

    import evo.main_ape as main_ape
    import evo.main_rpe as main_rpe
    from evo.core.metrics import PoseRelation, Unit

    predicted = np.asarray(predicted, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    if predicted.shape != ground_truth.shape:
        raise ValueError(
            f"Pose counts differ: prediction {len(predicted)}, reference {len(ground_truth)}"
        )
    valid = np.isfinite(predicted).all(axis=(1, 2)) & np.isfinite(ground_truth).all(
        axis=(1, 2)
    )
    timestamps = np.flatnonzero(valid).astype(np.float64)
    reference = _trajectory(ground_truth[valid], timestamps)
    estimate = _trajectory(predicted[valid], timestamps)
    estimate.align(reference, correct_scale=True)
    ate = main_ape.ape(
        reference,
        estimate,
        pose_relation=PoseRelation.translation_part,
    )

    def relative_rmse(relation):
        result = main_rpe.rpe(
            reference,
            estimate,
            pose_relation=relation,
            delta=1,
            delta_unit=Unit.frames,
            rel_delta_tol=0.01,
            all_pairs=True,
        )
        return float(result.stats["rmse"])

    return {
        "ate_rmse_m": float(ate.stats["rmse"]),
        "rpe_translation_rmse_m": relative_rmse(PoseRelation.translation_part),
        "rpe_rotation_rmse_deg": relative_rmse(PoseRelation.rotation_angle_deg),
    }


def _trajectory(poses: np.ndarray, timestamps: np.ndarray):
    from evo.core.trajectory import PoseTrajectory3D

    poses = poses.copy()
    left, _, right = np.linalg.svd(poses[:, :3, :3])
    left[np.linalg.det(left @ right) < 0, :, -1] *= -1
    poses[:, :3, :3] = left @ right
    return PoseTrajectory3D(
        poses_se3=poses,
        timestamps=timestamps,
    )

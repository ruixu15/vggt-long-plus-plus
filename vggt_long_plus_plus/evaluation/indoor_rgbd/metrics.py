"""Dense reconstruction metrics with pixel correspondence alignment.

Adapted registration and metric routines; source and terms in licenses/README.md.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

VOXEL_SIZE_M = 4.0 / 512.0
F1_THRESHOLD_M = 0.05


def apply_transform(points: np.ndarray, transformation: np.ndarray) -> np.ndarray:
    original_shape = points.shape
    xyz = points[..., :3]
    xyz_flat = xyz.reshape(-1, 3)
    ones = np.ones((xyz_flat.shape[0], 1))
    xyz_homogeneous = np.hstack([xyz_flat, ones])
    xyz_transformed = xyz_homogeneous @ transformation.T
    xyz_transformed = xyz_transformed[:, :3] / xyz_transformed[:, 3:4]
    xyz_transformed = xyz_transformed.reshape(original_shape[:-1] + (3,))
    if original_shape[-1] > 3:
        additional_dims = points[..., 3:]
        result = np.concatenate([xyz_transformed, additional_dims], axis=-1)
    else:
        result = xyz_transformed
    return result


def umeyama_registration(
    source_points: np.ndarray, target_points: np.ndarray
) -> np.ndarray:
    source_xyz = source_points[..., :3].reshape(-1, 3).astype(np.float64)
    target_xyz = target_points[..., :3].reshape(-1, 3).astype(np.float64)
    X = source_xyz.T
    Y = target_xyz.T
    mu_x = X.mean(axis=1, keepdims=True)
    mu_y = Y.mean(axis=1, keepdims=True)
    X_centered = X - mu_x
    Y_centered = Y - mu_y
    var_x = np.square(X_centered).sum() / X.shape[1]
    cov_xy = Y_centered @ X_centered.T / X.shape[1]
    U, D, VH = np.linalg.svd(cov_xy)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(VH) < 0:
        S[2, 2] = -1
    R = U @ S @ VH
    c = np.trace(np.diag(D) @ S) / var_x
    t = mu_y - c * R @ mu_x
    transformation = np.eye(4)
    transformation[:3, :3] = c * R
    transformation[:3, 3:4] = t
    return transformation


def icp_registration(
    source_points: np.ndarray,
    target_points: np.ndarray,
    icp_threshold: float = 0.1,
    max_iterations: int = 20,
    tolerance: float = 1e-06,
) -> np.ndarray:
    source_xyz = source_points[..., :3].reshape(-1, 3)
    target_xyz = target_points[..., :3].reshape(-1, 3)
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(source_xyz)
    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(target_xyz)
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=tolerance,
        relative_rmse=tolerance,
        max_iteration=max_iterations,
    )
    init_transformation = np.eye(4)
    reg_result = o3d.pipelines.registration.registration_icp(
        source=source_pcd,
        target=target_pcd,
        max_correspondence_distance=icp_threshold,
        init=init_transformation,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=criteria,
    )
    transformation = np.asarray(reg_result.transformation)
    return transformation


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    if points.shape[1] >= 6:
        pcd.colors = o3d.utility.Vector3dVector(points[:, 3:6])
    pcd_down = pcd.voxel_down_sample(voxel_size)
    xyz = np.asarray(pcd_down.points)
    if points.shape[1] >= 6:
        rgb = np.asarray(pcd_down.colors)
        return np.hstack([xyz, rgb]).astype(np.float32)
    return xyz.astype(np.float32)


def evaluate_point_grids(gt, pred) -> dict:
    """Align common valid pixels, then compare full valid reference geometry."""
    indices = pred.get_frame_indices()
    gt_points, gt_mask = gt.load_point_grid()
    pred_points, pred_mask = pred.load_point_grid()
    if pred_points.shape[1:] != gt_points.shape[1:]:
        raise ValueError(
            "Predicted and reference pointmaps must use the same pixel grid"
        )
    if np.array_equal(indices, np.arange(len(gt_points))):
        common = gt_mask & pred_mask
        reference_pairs = gt_points[common]
    else:
        indices = np.asarray(indices, dtype=np.intp)
        if np.any(indices < 0) or np.any(indices >= len(gt_points)):
            raise ValueError(
                "Predicted frame indices are outside the reference sequence"
            )
        common = gt_mask[indices] & pred_mask
        reference_pairs = gt_points[indices][common]
    predicted_pairs = pred_points[common]
    if len(reference_pairs) < 6:
        raise ValueError("Dense alignment requires at least six corresponding points")
    similarity = umeyama_registration(predicted_pairs, reference_pairs)
    del reference_pairs, pred_points, pred_mask, common
    reference = voxel_downsample(gt_points[gt_mask], VOXEL_SIZE_M)
    del gt_points, gt_mask
    predicted = voxel_downsample(
        apply_transform(predicted_pairs, similarity), VOXEL_SIZE_M
    )
    del predicted_pairs
    transform = icp_registration(
        predicted,
        reference,
        icp_threshold=0.1,
        max_iterations=20,
        tolerance=1e-6,
    )
    predicted = apply_transform(predicted, transform)
    accuracy_distances = cKDTree(reference).query(predicted, workers=2)[0]
    completeness_distances = cKDTree(predicted).query(reference, workers=2)[0]
    accuracy = float(np.mean(accuracy_distances))
    completeness = float(np.mean(completeness_distances))
    precision = float(np.mean(accuracy_distances < F1_THRESHOLD_M) * 100)
    recall = float(np.mean(completeness_distances < F1_THRESHOLD_M) * 100)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = dict(
        accuracy=accuracy,
        completeness=completeness,
        chamfer=(accuracy + completeness) / 2,
        precision=precision,
        recall=recall,
        f1=f1,
    )
    return result

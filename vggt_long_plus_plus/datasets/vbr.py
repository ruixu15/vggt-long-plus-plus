"""Associate decoded VBR left-camera frames and reference poses by timestamp."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def timestamp_seconds(value):
    try:
        number = float(value)
    except ValueError:
        return float(np.datetime64(value, "ns").astype("int64") / 1e9)
    magnitude = abs(number)
    for lower_bound, divisor in ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3)):
        if magnitude >= lower_bound:
            return number / divisor
    return number


def read_timestamps(path):
    rows = path.read_text().splitlines()
    return np.array(
        [
            timestamp_seconds(row.split()[0])
            for row in rows
            if row.strip() and not row.lstrip().startswith("#")
        ]
    )


def read_lidar_poses(path):
    rows = [line.replace(",", " ") for line in path.read_text().splitlines()]
    samples = np.loadtxt(rows, dtype=np.float64, ndmin=2)
    poses = np.tile(np.eye(4), (len(samples), 1, 1))
    quaternions = samples[:, 4:8]
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    poses[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
    poses[:, :3, 3] = samples[:, 1:4]
    return np.array([timestamp_seconds(t) for t in samples[:, 0]]), poses


def synchronized_frames(image_times, lidar_times):
    """Keep camera frames within 10 ms of a LiDAR measurement."""
    right = np.searchsorted(lidar_times, image_times)
    before = lidar_times[np.clip(right - 1, 0, len(lidar_times) - 1)]
    after = lidar_times[np.minimum(right, len(lidar_times) - 1)]
    distance = np.minimum(np.abs(image_times - before), np.abs(image_times - after))
    return np.flatnonzero(distance <= 0.01)


def associate_poses(image_times, gt_times):
    """Associate timestamps in order, using each reference pose at most once."""
    previous = -1
    for frame, t in enumerate(image_times):
        right = int(np.searchsorted(gt_times, t))
        candidates = [j for j in (right - 1, right) if previous < j < len(gt_times)]
        if candidates:
            j = min(candidates, key=lambda j: abs(gt_times[j] - t))
            if abs(gt_times[j] - t) <= 0.03:
                yield frame, j
                previous = j


def synchronize_sequence(root, ground_truth, calibration):
    images = sorted((root / "camera_left/data").glob("*.png"))
    image_times = read_timestamps(root / "camera_left/timestamps.txt")
    lidar_times = read_timestamps(root / "ouster_points/timestamps.txt")
    if len(images) != len(image_times) or not len(lidar_times):
        raise ValueError(
            "VBR image and LiDAR timestamps do not match the decoded streams"
        )
    frames = synchronized_frames(image_times, lidar_times)
    gt_times, poses = read_lidar_poses(ground_truth)
    matches = list(associate_poses(image_times[frames], gt_times))
    if not matches:
        raise ValueError("No synchronized VBR frames have a reference pose")
    calib = yaml.safe_load(calibration.read_text())
    camera_to_lidar = np.linalg.inv(calib["lidar"]["T_b"]) @ calib["cam_l"]["T_b"]
    with (root / "frames.txt").open("w") as output:
        for frame, _ in matches:
            print(images[frames[frame]].relative_to(root), file=output)
    camera_poses = poses[[j for _, j in matches]] @ camera_to_lidar
    np.savetxt(
        root / "ground_truth.txt", camera_poses[:, :3].reshape(-1, 12), fmt="%.12e"
    )


def prepare(source, destination, sequence):
    site = sequence.rsplit("_", 1)[0]
    candidates = (
        source / "vbr_slam" / site / sequence,
        source / site / sequence,
        source / sequence,
        source,
    )
    raw = next((p for p in candidates if (p / f"{sequence}_gt.txt").is_file()), None)
    if raw is None:
        raise FileNotFoundError(f"Missing {sequence}_gt.txt under {source}")
    if (raw / "camera_left/timestamps.txt").is_file():
        shutil.copytree(raw / "camera_left", destination / "camera_left")
        (destination / "ouster_points").mkdir()
        shutil.copy2(
            raw / "ouster_points/timestamps.txt", destination / "ouster_points"
        )
    else:
        if not any(raw.glob("*.bag")):
            raise FileNotFoundError(f"No camera stream or ROS bags in {raw}")
        if not shutil.which("vbr"):
            raise FileNotFoundError(
                "Install vbr-devkit to decode raw VBR bags (see README)"
            )
        with TemporaryDirectory(dir=destination.parent) as tmp:
            decoded = Path(tmp) / "decoded"
            subprocess.run(
                ["vbr", "convert", "kitti", str(raw), str(decoded)], check=True
            )
            destination.mkdir()
            (decoded / "camera_left").rename(destination / "camera_left")
            (destination / "ouster_points").mkdir()
            (decoded / "ouster_points/timestamps.txt").rename(
                destination / "ouster_points/timestamps.txt"
            )
    synchronize_sequence(
        destination, raw / f"{sequence}_gt.txt", raw / "vbr_calib.yaml"
    )

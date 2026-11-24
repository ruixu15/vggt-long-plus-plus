"""Rectify Oxford Spires RGB images and associate camera reference poses.

Adapted preprocessing conventions; source and terms in licenses/README.md.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from tqdm import tqdm

SOURCE_SEQUENCES = (
    "2024-03-12-keble-college-02",
    "2024-03-12-keble-college-03",
    "2024-03-12-keble-college-04",
    "2024-03-12-keble-college-05",
    "2024-03-13-observatory-quarter-01",
    "2024-03-13-observatory-quarter-02",
    "2024-03-18-christ-church-02",
    "2024-03-18-christ-church-03",
    "2024-03-20-christ-church-05",
    "2024-05-20-bodleian-library-02",
)


class ImageRectifier:
    def __init__(self, calibration: Path):
        data = yaml.safe_load(calibration.read_text())
        values = data["camera_matrix"]["data"]
        k = np.array(
            [[values[0], 0.0, values[2]], [0.0, values[4], values[5]], [0.0, 0.0, 1.0]]
        )
        self.width, self.height = int(data["image_width"]), int(data["image_height"])
        self.intrinsics = k.copy()
        self.intrinsics[:2, 2] = [self.width / 2, self.height / 2]
        distortion = np.asarray(
            data["distortion_coefficients"]["data"], dtype=np.float64
        )
        self.maps = cv2.fisheye.initUndistortRectifyMap(
            k,
            distortion,
            np.eye(3),
            self.intrinsics,
            (self.width, self.height),
            cv2.CV_32FC1,
        )

    def rectify(self, image):
        return cv2.remap(
            image,
            *self.maps,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )


def camera_to_base(calibration: Path) -> np.ndarray:
    data = yaml.safe_load(calibration.read_text())
    camera_from_lidar = np.asarray(
        data["cam0"]["T_cam_lidar"], dtype=np.float64
    ).reshape(4, 4)
    base_from_lidar = np.diag([-1.0, -1.0, 1.0, 1.0])
    base_from_lidar[2, 3] = 0.124
    return np.linalg.inv(camera_from_lidar @ np.linalg.inv(base_from_lidar))


def prepare_sequence(
    source,
    destination,
    rectifier,
    base_from_camera,
    *,
    max_frames=3840,
    max_time_gap=0.1,
):
    trajectory = np.loadtxt(source / "processed/trajectory/gt-tum.txt", ndmin=2)
    timestamps = trajectory[:, 0]
    image_dir = destination / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    poses = []
    with zipfile.ZipFile(source / "raw/images.zip") as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if n.startswith("cam0/") and n.lower().endswith(".jpg")
        )[:max_frames]
        for name in tqdm(names, desc=source.name, unit="frame"):
            differences = np.abs(timestamps - float(Path(name).stem))
            i = int(np.argmin(differences))
            if differences[i] > max_time_gap:
                continue
            raw = cv2.imdecode(
                np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR
            )
            if raw is None:
                raise ValueError(f"Unreadable RGB frame: {source.name}/{name}")
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(trajectory[i, 4:8]).as_matrix()
            pose[:3, 3] = trajectory[i, 1:4]
            poses.append(pose @ base_from_camera)
            path = image_dir / f"{len(poses) - 1:06d}.png"
            if not cv2.imwrite(str(path), rectifier.rectify(raw)):
                raise OSError(f"Cannot save {path}")
    np.savetxt(
        destination / "poses_c2w.txt", np.asarray(poses).reshape(-1, 16), fmt="%.10f"
    )
    k = rectifier.intrinsics
    (destination / "intrinsics.txt").write_text(
        f"{k[0, 0]:.10f} {k[1, 1]:.10f} {k[0, 2]:.10f} {k[1, 2]:.10f} {rectifier.width} {rectifier.height}\n"
    )
    return len(poses)


def prepare(source, destination, sequence):
    dated = next(name for name in SOURCE_SEQUENCES if name[11:] == sequence)
    calibration = source / "calibration"
    prepare_sequence(
        source / "sequences" / dated,
        destination,
        ImageRectifier(calibration / "cam0.yaml"),
        camera_to_base(calibration / "cam-lidar-imu.yaml"),
    )

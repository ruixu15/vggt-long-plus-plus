"""Read and write indexed RGB-D sequences and world-space pointmaps.

Adapted I/O routines and grid conventions; source and terms in licenses/README.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_exr(path: Path) -> np.ndarray:
    import Imath
    import OpenEXR

    image = OpenEXR.InputFile(str(path))
    try:
        header = image.header()
        bounds = header["dataWindow"]
        shape = (bounds.max.y - bounds.min.y + 1, bounds.max.x - bounds.min.x + 1)
        channels = header["channels"]
        names = ["R", "G", "B"] if all(k in channels for k in "RGB") else ["Y"]
        arrays = [
            np.frombuffer(
                image.channel(k, Imath.PixelType(Imath.PixelType.FLOAT)),
                dtype=np.float32,
            ).reshape(shape)
            for k in names
        ]
        return arrays[0] if len(arrays) == 1 else np.stack(arrays, axis=-1)
    finally:
        image.close()


def save_exr(values: np.ndarray, path: Path) -> None:
    import Imath
    import OpenEXR

    values = np.asarray(values, dtype=np.float32)
    names = ["Y"] if values.ndim == 2 else ["R", "G", "B"]
    header = OpenEXR.Header(values.shape[1], values.shape[0])
    header["channels"] = {
        k: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)) for k in names
    }
    image = OpenEXR.OutputFile(str(path), header)
    try:
        image.writePixels(
            {
                k: (values if values.ndim == 2 else values[..., i]).tobytes()
                for i, k in enumerate(names)
            }
        )
    finally:
        image.close()


def write_trajectory(path: Path, poses: np.ndarray) -> None:
    with path.open("w") as handle:
        handle.write("# frame_idx followed by row-major camera-to-world 3x4 matrix\n")
        for i, pose in enumerate(poses):
            if np.isfinite(pose).all():
                handle.write(
                    f"{i} " + " ".join(f"{v:.10f}" for v in pose[:3].ravel()) + "\n"
                )


def write_intrinsics(
    path: Path, intrinsics: np.ndarray, width: int, height: int
) -> None:
    with path.open("w") as handle:
        handle.write("# frame_idx fx fy cx cy width height\n")
        for i, intr in enumerate(intrinsics):
            handle.write(
                f"{i} " + " ".join(f"{v:.6f}" for v in intr) + f" {width} {height}\n"
            )


class RGBDSequence:
    """A reference or prediction directory with indexed camera and pixel grids."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.rgb_dir = self.root / "rgb"
        self.depth_dir = self.root / "depth"
        self.points_dir = self.root / "points"
        self.traj_file = self.root / "traj.txt"
        self.intrinsics_file = self.root / "intrinsics.txt"

    def get_num_frames(self):
        return (
            len(list(self.depth_dir.glob("*.exr")))
            if self.depth_dir.is_dir()
            else len(list(self.points_dir.glob("*.exr")))
        )

    def get_image_dimensions(self):
        with self.intrinsics_file.open() as handle:
            for line in handle:
                values = line.partition("#")[0].split()
                if values:
                    width, height = values[-2:]
                    return int(float(width)), int(float(height))
        raise ValueError(f"No camera intrinsics in {self.intrinsics_file}")

    def _point_files(self):
        return sorted(self.points_dir.glob("*.exr"), key=lambda path: int(path.stem))

    def get_frame_indices(self):
        if self.points_dir.is_dir():
            return [int(path.stem) for path in self._point_files()]
        return list(range(self.get_num_frames()))

    def load_trajectory(self):
        rows = np.loadtxt(self.traj_file, ndmin=2)
        poses = np.full((self.get_num_frames(), 4, 4), np.nan)
        indices = rows[:, 0].astype(int)
        poses[indices, :3] = rows[:, 1:].reshape(-1, 3, 4)
        poses[indices, 3] = [0, 0, 0, 1]
        return poses

    def load_intrinsics(self):
        rows = np.loadtxt(self.intrinsics_file, ndmin=2)
        intrinsics = np.full((self.get_num_frames(), 4), np.nan)
        intrinsics[rows[:, 0].astype(int)] = rows[:, 1:5]
        return intrinsics

    def load_point_grid(self):
        """Return world XYZ and validity, preserving native pixel ordering."""
        if self.points_dir.is_dir():
            files = self._point_files()
            if not files:
                raise ValueError(f"No pointmaps in {self.points_dir}")
            first = load_exr(files[0])
            if first.ndim != 3 or first.shape[-1] != 3:
                raise ValueError(f"Expected an XYZ pointmap in {files[0]}")
            points = np.empty((len(files), *first.shape), dtype=np.float32)
            points[0] = first
            for i, path in enumerate(files[1:], start=1):
                points[i] = load_exr(path)
            return points, np.isfinite(points).all(axis=-1) & np.any(
                points != 0, axis=-1
            )

        count = self.get_num_frames()
        width, height = self.get_image_dimensions()
        points = np.zeros((count, height, width, 3), dtype=np.float32)
        valid = np.zeros((count, height, width), dtype=bool)
        poses = self.load_trajectory()
        intrinsics = self.load_intrinsics()
        uu, vv = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        for i, (pose, intr) in enumerate(zip(poses, intrinsics, strict=True)):
            if not np.isfinite(pose).all() or not np.isfinite(intr).all():
                continue
            depth = load_exr(self.depth_dir / f"{i:06d}.exr")
            fx, fy, cx, cy = intr
            camera = np.stack(
                [(uu - cx) * depth / fx, (vv - cy) * depth / fy, depth], axis=-1
            )
            world = camera.reshape(-1, 3) @ pose[:3, :3].T + pose[None, :3, 3]
            valid[i] = (depth > 0.0001) & np.isfinite(depth)
            points[i] = world.reshape(height, width, 3)
            points[i, ~valid[i]] = 0
        return points, valid

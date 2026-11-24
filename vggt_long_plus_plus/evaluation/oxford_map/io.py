"""Data formats used by the reference builder and the public submission interface."""

from pathlib import Path

import numpy as np

from .geometry import HEIGHT, WIDTH


def choose_backend(name):
    if name != "auto":
        return name
    try:
        import cupy

        return "cuda" if cupy.cuda.runtime.getDeviceCount() else "cpu"
    except (ImportError, OSError, RuntimeError):
        return "cpu"


def _e57_xyz(path):
    """Read Cartesian returns in scan order and apply each survey pose once."""
    import pye57

    axes = ["cartesianX", "cartesianY", "cartesianZ"]
    with pye57.E57(str(path)) as survey:
        headers = [survey.get_header(i) for i in range(survey.scan_count)]
        capacity = sum(h.point_count for h in headers)
        xyz = np.empty((capacity, 3), dtype=np.float32)
        offset = 0
        for header in headers:
            valid_state = "cartesianInvalidState"
            fields = axes + (
                [valid_state] if valid_state in header.point_fields else []
            )
            rotation = header.rotation_matrix if header.has_pose() else np.eye(3)
            translation = header.translation if header.has_pose() else np.zeros(3)
            has_transform = np.any(translation) or not np.array_equal(
                rotation, np.eye(3)
            )
            data, buffers = survey.make_buffers(
                fields, min(500_000, max(1, header.point_count))
            )
            reader = header.points.reader(buffers)
            try:
                while n := reader.read():
                    local = np.column_stack([data[a][:n] for a in axes])
                    if valid_state in data:
                        local = local[data[valid_state][:n] == 0]
                    end = offset + len(local)
                    if has_transform:
                        local = np.einsum("ij,kj->ik", local, rotation) + translation
                    xyz[offset:end] = local
                    offset = end
            finally:
                reader.close()
    return xyz[:offset]


def load_scan(path):
    """Read the merged metric survey in site coordinates (PCD, E57 or XYZ .npy)."""
    path = Path(path)
    if path.suffix.lower() == ".e57":
        return _e57_xyz(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, mmap_mode="r")

    header = {}
    with path.open("rb") as stream:
        for line in stream:
            fields = line.decode("ascii").split()
            if fields and not fields[0].startswith("#"):
                header[fields[0]] = fields[1:]
                if fields[0] == "DATA":
                    break
        offset = stream.tell()
    if header["DATA"] != ["binary"]:
        raise NotImplementedError("Oxford survey PCDs use uncompressed binary records")

    names = header["FIELDS"]
    sizes = np.array(header["SIZE"], dtype=int)
    counts = np.array(header.get("COUNT", [1] * len(names)), dtype=int)
    boundaries = np.r_[0, np.cumsum(sizes * counts)]
    stride = int(boundaries[-1])
    count = (
        int(header["POINTS"][0])
        if "POINTS" in header
        else int(header["WIDTH"][0]) * int(header["HEIGHT"][0])
    )
    records = np.memmap(
        path, dtype=np.uint8, mode="r", offset=offset, shape=(count, stride)
    )
    axes = [names.index(axis) for axis in "xyz"]
    kinds = {"F": "f", "I": "i", "U": "u"}
    dtypes = [np.dtype(f"<{kinds[header['TYPE'][i]]}{sizes[i]}") for i in axes]
    x = axes[0]
    # Consecutive XYZ fields (including XYZ + colour) can share the mapped records.
    if dtypes[0] == dtypes[1] == dtypes[2] and np.all(
        np.diff(boundaries[axes]) == sizes[x]
    ):
        return np.ndarray(
            (count, 3),
            dtype=dtypes[0],
            buffer=records,
            offset=boundaries[x],
            strides=(stride, sizes[x]),
        )
    return np.column_stack(
        [
            np.ndarray(
                (count,),
                dtype=dtype,
                buffer=records,
                offset=boundaries[i],
                strides=(stride,),
            )
            for i, dtype in zip(axes, dtypes)
        ]
    )


def sequence_data(directory, calibration):
    """Read the actual ordered rectified front-camera split, in the TLS world frame."""
    import cv2
    import yaml

    raw_ids = sorted(int(p.stem) for p in (directory / "images").glob("*.png"))
    ids = np.asarray(raw_ids, dtype=np.int64)
    poses = np.loadtxt(directory / "poses_c2w.txt").reshape(-1, 4, 4)
    fx, fy, cx, cy, w, h = np.loadtxt(directory / "intrinsics.txt")
    cal = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    w, h = int(w), int(h)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    orig = np.asarray(cal["camera_matrix"]["data"], dtype=float).reshape(3, 3)
    distortion = np.asarray(cal["distortion_coefficients"]["data"], dtype=float)
    mx, my = cv2.fisheye.initUndistortRectifyMap(
        orig, distortion, np.eye(3), k, (w, h), cv2.CV_32FC1
    )
    support = ((mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1)).astype(np.float32)
    support = (
        cv2.resize(support, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) >= 0.9999
    )
    sx, sy = WIDTH / w, HEIGHT / h
    return (
        ids,
        poses,
        np.array([fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5]),
        support,
    )

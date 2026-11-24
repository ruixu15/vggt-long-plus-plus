"""Identify the dense prediction format for a single sequence."""

from pathlib import Path


def uses_local_chunks(path: Path, benchmark: str) -> bool:
    native = (path / "map_cameras.npz").is_file() and (path / "local").is_dir()
    points = path / "points"
    if benchmark == "oxford_spires":
        external = (path / "trajectory.npz").is_file() and any(points.glob("*.npy"))
        expected = "trajectory.npz and points/*.npy"
    else:
        external = any(points.glob("*.exr")) or (
            (path / "traj.txt").is_file()
            and (path / "intrinsics.txt").is_file()
            and any((path / "depth").glob("*.exr"))
        )
        expected = "points/*.exr or depth/*.exr with traj.txt and intrinsics.txt"

    if native and external:
        raise ValueError(
            f"{path} contains both VGGT-Long++ output and external predictions. "
            "Pass a directory containing one of these formats."
        )
    if not (native or external):
        raise ValueError(
            f"Unrecognized prediction directory {path}. "
            f"Expected map_cameras.npz and local/, or {expected}."
        )
    return native

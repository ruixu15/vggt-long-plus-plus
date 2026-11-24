"""Prepare a benchmark's evaluation sequences from the official downloads."""

import fcntl
import filecmp
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from vggt_long_plus_plus.config import load_config

from .archives import unpack


def prepare_kitti(source, stage, sequence):
    pose = f"dataset/poses/{sequence}.txt"
    images = f"dataset/sequences/{sequence}/image_2/"
    unpack(source / "data_odometry_poses.zip", stage, lambda n: n == pose, "dataset/")
    unpack(
        source / "data_odometry_color.zip",
        stage,
        lambda n: n.startswith(images) and n.endswith(".png"),
        "dataset/",
    )


def sequence_ready(benchmark, root, sequence):
    """Recognize both existing benchmark layouts and sequences prepared here."""
    directory = root / sequence
    if benchmark == "kitti":
        cameras = root / "poses" / f"{sequence}.txt"
        frames = root.glob(f"sequences/{sequence}/image_2/*.png")
    elif benchmark == "oxford_spires":
        if not (directory / "intrinsics.txt").is_file():
            return False
        cameras = directory / "poses_c2w.txt"
        frames = (directory / "images").glob("*.png")
    elif benchmark == "vbr":
        listing = directory / "frames.txt"
        if not listing.is_file():
            return False
        cameras = directory / "ground_truth.txt"
        frames = [directory / name for name in listing.read_text().splitlines() if name]
        if not all(p.is_file() for p in frames):
            return False
    else:
        gt = directory / "gt"
        if not (gt / "traj.txt").is_file():
            return False
        cameras = gt / "intrinsics.txt"
        frames = list((gt / "rgb").glob("*.png"))
        if {p.stem for p in frames} != {p.stem for p in (gt / "depth").glob("*.exr")}:
            return False
    if not cameras.is_file():
        return False
    with cameras.open() as f:
        count = sum(
            1 for line in f if line.strip() and not line.lstrip().startswith("#")
        )
    return count > 0 and count == sum(1 for _ in frames)


def publish_sequence(stage, root):
    """Check existing files before publishing, including partial KITTI layouts."""
    pending = []

    def check(source, target):
        if not target.exists() and not target.is_symlink():
            pending.append((source, target))
        elif source.is_dir() and target.is_dir():
            for child in source.iterdir():
                check(child, target / child.name)
        elif not (
            source.is_file()
            and target.is_file()
            and filecmp.cmp(source, target, shallow=False)
        ):
            raise FileExistsError(f"Existing file differs from the download: {target}")

    lock = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for child in sorted(stage.iterdir()):
            check(child, root / child.name)
        for source, target in pending:
            source.rename(target)
    finally:
        os.close(lock)


def prepare_sequence(benchmark, sequence, source, root, workers):
    if sequence_ready(benchmark, root, sequence):
        print(f"Already prepared: {sequence} in {root}")
        return
    if not source.exists():
        raise FileNotFoundError(f"Download source does not exist: {source}")

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{sequence}-", dir=root) as tmp:
        stage = Path(tmp)
        if benchmark == "kitti":
            prepare_kitti(source, stage, sequence)
        elif benchmark == "oxford_spires":
            from .oxford_spires import prepare

            prepare(source, stage / sequence, sequence)
        elif benchmark == "vbr":
            from .vbr import prepare

            prepare(source, stage / sequence, sequence)
        else:
            from .indoor_rgbd import prepare

            prepare(source, stage / sequence, benchmark, sequence, workers)
        if not sequence_ready(benchmark, stage, sequence):
            raise ValueError(f"Incomplete images or reference data in {source}")
        publish_sequence(stage, root)
    if not sequence_ready(benchmark, root, sequence):
        raise ValueError(f"Existing sequence files in {root} do not match the download")
    print(f"Prepared {sequence} in {root}")


def prepare_benchmark(benchmark, *, source=None, output=None, sequence=None, workers=2):
    dataset = load_config(benchmark)["dataset"]
    sequences = dataset["sequences"]
    if sequence is not None:
        if sequence not in sequences:
            raise ValueError(f"Unknown sequence. Available: {', '.join(sequences)}")
        sequences = [sequence]
    if workers < 1:
        raise ValueError("--workers must be positive")
    root = output or Path(dataset["root"])
    source = (source or Path("downloads") / benchmark).resolve()
    for name in sequences:
        try:
            prepare_sequence(benchmark, name, source, root, workers)
        except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
            raise ValueError(f"Failed to prepare {benchmark}/{name}: {exc}") from exc

"""Prepare the 7-Scenes and NeuralRGBD evaluation RGB and depth grids."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from vggt_long_plus_plus.storage.rgbd import (
    RGBDSequence,
    save_exr,
    write_intrinsics,
    write_trajectory,
)

from .archives import unpack
from .indoor_source import IndoorSource


def prepare_scene(artifact, source, workers):
    """Write references in bounded batches while preserving input order."""
    frames = [frame for frame in source.frame_ids() if frame % 5 == 0]
    if not frames:
        raise ValueError(f"No input frames in {source.root}")
    artifact.rgb_dir.mkdir(parents=True, exist_ok=True)
    artifact.depth_dir.mkdir(exist_ok=True)
    poses = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(frames), workers):
            batch = frames[start : start + workers]
            for i, (rgb, depth, pose) in enumerate(
                pool.map(source.read_frame, batch), start
            ):
                height, width = rgb.shape[:2]
                if not cv2.imwrite(
                    str(artifact.rgb_dir / f"{i:06d}.png"), rgb[..., ::-1]
                ):
                    raise OSError(f"Cannot write RGB frame {i}")
                save_exr(depth, artifact.depth_dir / f"{i:06d}.exr")
                poses.append(pose)
    write_trajectory(artifact.traj_file, np.asarray(poses))
    intrinsics = np.tile(source.intrinsics, (len(poses), 1))
    write_intrinsics(artifact.intrinsics_file, intrinsics, width, height)


def prepare(source, destination, benchmark, sequence, workers):
    scene = sequence.replace("_seq-", "/seq-")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        raw = source
        if benchmark == "7scenes":
            site, seq = scene.split("/")
            if not (raw / scene).is_dir():
                raw = Path(tmp)
                nested = f"{site}/{seq}.zip"
                archive = source / nested
                if not archive.is_file():
                    unpack(source / f"{site}.zip", raw, lambda n: n == nested)
                    archive = raw / nested
                unpack(archive, raw / site, lambda n: n.startswith(seq + "/"))
        elif not (raw / scene / "poses.txt").is_file():
            raw = Path(tmp)
            archive = source if source.is_file() else source / "neural_rgbd_data.zip"
            unpack(
                archive,
                raw,
                lambda n: (
                    n.startswith((scene + "/images/", scene + "/depth/"))
                    or n in {scene + "/poses.txt", scene + "/focal.txt"}
                ),
            )
        prepare_scene(
            RGBDSequence(destination / "gt"),
            IndoorSource(raw / scene, benchmark),
            workers,
        )

"""Compact local predictions and depth-layer corrections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from vggt_long_plus_plus.geometry.depth_alignment import DepthLayers
from vggt_long_plus_plus.geometry.pinhole import DepthMap


@dataclass(frozen=True)
class PointMapSample:
    points: np.ndarray
    flat_indices: np.ndarray
    image_size: tuple[int, int]
    layer_ids: np.ndarray
    center: np.ndarray


def _read_metadata(path):
    return json.loads(path.read_text())


class PredictionStore:
    """Store camera parameters and depth once per local chunk."""

    def __init__(self, root):
        self.root = Path(root)
        self._latest = None
        self._metadata = lru_cache(maxsize=64)(_read_metadata)

    def window_dir(self, chunk_id):
        return self.root / f"window_{chunk_id:06d}"

    def save(self, chunk_id, output, layers=None):
        target = self.window_dir(chunk_id)
        target.mkdir(parents=True)
        ids = list(output.frame_ids)
        for name in ("local_poses", "intrinsics"):
            values = getattr(output, name)
            np.save(target / f"{name}.npy", np.stack([values[f] for f in ids]))
        for name in ("depth", "depth_confidence"):
            self._save_archive(target / f"{name}.npz", getattr(output, name))
        (target / "metadata.json").write_text(
            json.dumps({"frame_ids": ids, "image_size": list(output.image_size)})
        )

        if output.motion is not None:
            self._save_archive(target / "motion.npz", output.motion, ZIP_DEFLATED)
        if layers is not None:
            self._save_depth_alignment(chunk_id, layers)
        # The mapper reads the latest window from memory and older ones from disk.
        self._latest = chunk_id, output, layers or {}

    def load_window_metadata(self, chunk_id):
        return self._metadata(self.window_dir(chunk_id) / "metadata.json")

    def load_motion(self, chunk_id, *fields):
        recent = self._latest
        if recent is not None and recent[0] == chunk_id:
            return tuple(recent[1].motion[k] for k in fields)
        with np.load(self.window_dir(chunk_id) / "motion.npz") as data:
            return tuple(data[k] for k in fields)

    def load_field(self, chunk_id, field, frame_ids=None):
        ids = self.load_window_metadata(chunk_id)["frame_ids"]
        frames = ids if frame_ids is None else frame_ids
        target = self.window_dir(chunk_id)
        if field in ("local_poses", "intrinsics"):
            array = np.load(target / f"{field}.npy")
            slots = {frame: i for i, frame in enumerate(ids)}
            return {f: array[slots[f]] for f in frames}
        return self._load_archive(target / f"{field}.npz", frames)

    def _save_depth_alignment(
        self, chunk_id: int, frames: dict[int, DepthLayers]
    ) -> None:
        """Persist mapping-only geometry separately from immutable predictions."""
        target = self.window_dir(chunk_id)
        self._save_archive(
            target / "depth_labels.npz",
            {frame: item.labels for frame, item in frames.items()},
            ZIP_DEFLATED,
        )
        self.save_depth_log_scales(
            chunk_id, {frame: item.log_scales for frame, item in frames.items()}
        )

    def save_depth_log_scales(
        self, chunk_id: int, values: dict[int, np.ndarray]
    ) -> None:
        target = self.window_dir(chunk_id)
        with NamedTemporaryFile(dir=target, delete=False) as handle:
            staged = Path(handle.name)
        try:
            self._save_archive(staged, values)
            staged.replace(target / "depth_log_scales.npz")
        finally:
            staged.unlink(missing_ok=True)

    def load_depth_log_scales(
        self, chunk_id: int, frame_ids: list[int]
    ) -> dict[int, np.ndarray]:
        path = self.window_dir(chunk_id) / "depth_log_scales.npz"
        return self._load_archive(path, frame_ids) if path.exists() else {}

    def load_depth_layers(
        self, chunk_id: int, frame_ids: list[int]
    ) -> dict[int, DepthLayers]:
        target = self.window_dir(chunk_id)
        scales = self.load_depth_log_scales(chunk_id, frame_ids)
        if not scales:
            return {}
        labels = self._load_archive(target / "depth_labels.npz", frame_ids)
        return {frame: DepthLayers(labels[frame], scales[frame]) for frame in frame_ids}

    def load_geometry(self, chunk_id, frames):
        if not frames:
            return {}
        depth, intrinsics, poses = (
            self.load_field(chunk_id, name, frames)
            for name in ("depth", "intrinsics", "local_poses")
        )
        layers = self.load_depth_layers(chunk_id, frames)
        return {
            f: DepthMap(depth[f], intrinsics[f], poses[f], layers.get(f))
            for f in frames
        }

    def sample_point_map(
        self,
        chunk_id,
        frame_ids,
        *,
        confidence_threshold_ratio,
        sample_ratio,
        rng=None,
        apply_depth_alignment=True,
        static_only=False,
    ):
        recent = self._latest
        if not apply_depth_alignment and recent is not None and recent[0] == chunk_id:
            _, output, layers = recent
            maps = {
                f: DepthMap(
                    output.depth[f],
                    output.intrinsics[f],
                    output.local_poses[f],
                    layers.get(f),
                )
                for f in frame_ids
            }
            confidence = output.depth_confidence
        else:
            maps = self.load_geometry(chunk_id, frame_ids)
            if confidence_threshold_ratio is not None:
                confidence = self.load_field(chunk_id, "depth_confidence", frame_ids)
        if static_only:
            ids, masks = self.load_motion(chunk_id, "frames", "dynamic")
            moving = dict(zip(ids, masks, strict=True))
        samples = {}
        for frame, view in maps.items():
            valid = view.validity().ravel()
            if confidence_threshold_ratio is not None:
                values = confidence[frame].ravel()
                finite = np.isfinite(values)
                median = np.median(values[finite]) if np.any(finite) else np.inf
                valid &= (
                    finite
                    & (values >= confidence_threshold_ratio * median)
                    & (values > 1e-5)
                )
            if static_only:
                valid[moving[frame].ravel()] = False
            indices = np.flatnonzero(valid)
            if sample_ratio < 1:
                indices = rng.choice(
                    indices, int(len(indices) * sample_ratio), replace=False
                )
            labels = (
                view.layer.labels.ravel()[indices]
                if view.layer
                else np.zeros(len(indices), np.int32)
            )
            points = view.world_points(indices, corrected=apply_depth_alignment)
            samples[frame] = PointMapSample(
                points, indices, view.depth.shape, labels, view.center
            )
        return samples

    @staticmethod
    def _save_archive(path, values, compression=ZIP_STORED):
        with ZipFile(path, "w", compression=compression, compresslevel=1) as archive:
            for key, value in values.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as handle:
                    np.lib.format.write_array(
                        handle, np.asarray(value), allow_pickle=False
                    )

    @staticmethod
    def _load_archive(path, frame_ids):
        with np.load(path) as archive:
            return {f: archive[str(f)] for f in frame_ids}

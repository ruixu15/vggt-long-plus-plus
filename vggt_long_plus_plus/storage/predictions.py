"""Compact local predictions and depth-layer corrections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from vggt_long_plus_plus.geometry.depth_alignment import DepthLayers
from vggt_long_plus_plus.geometry.pinhole import PinholeCamera, depth_map, world_points


@dataclass(frozen=True)
class PointMapSample:
    points: np.ndarray
    flat_indices: np.ndarray
    image_size: tuple[int, int]
    layer_ids: np.ndarray | None = None
    center: np.ndarray | None = None


class PredictionStore:
    """Store camera parameters and depth once per local chunk."""

    def __init__(self, root):
        self.root = Path(root)

    def window_dir(self, chunk_id):
        return self.root / f"window_{chunk_id:06d}"

    def save(self, chunk_id, output):
        target = self.window_dir(chunk_id)
        target.mkdir(parents=True)
        ids = list(output.frame_ids)
        for name in ("local_poses", "intrinsics"):
            values = getattr(output, name)
            np.save(target / f"{name}.npy", np.stack([values[f] for f in ids]))
        for name in ("depth", "depth_confidence"):
            self._save_archive(target / f"{name}.npz", getattr(output, name), ids, name)
        (target / "metadata.json").write_text(
            json.dumps({"frame_ids": ids, "image_size": list(output.image_size)})
        )

    @lru_cache(maxsize=64)
    def load_window_metadata(self, chunk_id):
        return json.loads((self.window_dir(chunk_id) / "metadata.json").read_text())

    def load_field(self, chunk_id, field, frame_ids=None):
        ids = self.load_window_metadata(chunk_id)["frame_ids"]
        frames = ids if frame_ids is None else frame_ids
        target = self.window_dir(chunk_id)
        if field in ("local_poses", "intrinsics"):
            array = np.load(target / f"{field}.npy")
            slots = {frame: i for i, frame in enumerate(ids)}
            return {f: array[slots[f]] for f in frames}
        if field == "point_map":
            depth, intrinsics, poses = (
                self.load_field(chunk_id, name, frames)
                for name in ("depth", "intrinsics", "local_poses")
            )
            return {f: world_points(depth[f], intrinsics[f], poses[f]) for f in frames}
        if field == "point_confidence":
            field = "depth_confidence"
        return self._load_archive(target / f"{field}.npz", frames)

    def save_depth_alignment(
        self, chunk_id: int, frames: dict[int, DepthLayers]
    ) -> None:
        """Persist mapping-only geometry separately from immutable predictions."""
        target = self.window_dir(chunk_id)
        self._save_archive(
            target / "depth_labels.npz",
            {frame: item.labels for frame, item in frames.items()},
            list(frames),
            "depth_labels",
        )
        self.save_depth_log_scales(
            chunk_id, {frame: item.log_scales for frame, item in frames.items()}
        )

    def save_depth_log_scales(
        self, chunk_id: int, values: dict[int, np.ndarray]
    ) -> None:
        target = self.window_dir(chunk_id)
        with TemporaryDirectory(prefix=".depth_alignment_", dir=target) as workdir:
            staged = Path(workdir) / "depth_log_scales.npz"
            self._save_archive(staged, values, list(values), "depth_log_scales")
            staged.replace(target / staged.name)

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

    def sample_point_map(
        self,
        chunk_id,
        frame_ids,
        *,
        confidence_threshold_ratio,
        sample_ratio,
        rng=None,
        filter_confidence=True,
        apply_depth_alignment=True,
    ):
        depth, intrinsics, poses = (
            self.load_field(chunk_id, name, frame_ids)
            for name in ("depth", "intrinsics", "local_poses")
        )
        confidence = (
            self.load_field(chunk_id, "depth_confidence", frame_ids)
            if filter_confidence
            else {}
        )
        layers = self.load_depth_layers(chunk_id, frame_ids)
        samples = {}
        for frame in frame_ids:
            z = depth_map(depth[frame])
            camera = PinholeCamera(intrinsics[frame], poses[frame])
            valid = camera.validity(z).ravel()
            if filter_confidence:
                values = confidence[frame].ravel()
                finite = np.isfinite(values)
                median = np.median(values[finite]) if np.any(finite) else np.inf
                valid &= (
                    finite
                    & (values >= confidence_threshold_ratio * median)
                    & (values > 1e-5)
                )
            indices = np.flatnonzero(valid)
            if sample_ratio < 1:
                indices = rng.choice(
                    indices, int(len(indices) * sample_ratio), replace=False
                )
            points = camera.world_points(z, flat_indices=indices)
            labels = np.zeros(len(indices), dtype=np.int32)
            center = poses[frame][:3, 3]
            if frame in layers:
                layer = layers[frame]
                labels = layer.labels.ravel()[indices]
                if apply_depth_alignment:
                    points = center + np.exp(layer.log_scales[labels])[:, None] * (
                        points - center
                    )
            samples[frame] = PointMapSample(points, indices, z.shape, labels, center)
        return samples

    @staticmethod
    def _save_archive(path, values, frame_ids, field):
        compression = ZIP_DEFLATED if field == "depth_labels" else ZIP_STORED
        with ZipFile(path, "w", compression=compression, compresslevel=1) as archive:
            for frame in frame_ids:
                with archive.open(f"{frame}.npy", "w", force_zip64=True) as handle:
                    np.lib.format.write_array(
                        handle, np.asarray(values[frame]), allow_pickle=False
                    )

    @staticmethod
    def _load_archive(path, frame_ids):
        with np.load(path) as archive:
            return {f: archive[str(f)] for f in frame_ids}

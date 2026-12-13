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
from vggt_long_plus_plus.geometry.pinhole import PinholeCamera, depth_map


@dataclass(frozen=True)
class PointMapSample:
    points: np.ndarray
    flat_indices: np.ndarray
    image_size: tuple[int, int]
    layer_ids: np.ndarray | None = None
    center: np.ndarray | None = None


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
            self._save_archive(target / f"{name}.npz", getattr(output, name), ids, name)
        (target / "metadata.json").write_text(
            json.dumps({"frame_ids": ids, "image_size": list(output.image_size)})
        )

        if layers is not None:
            self._save_depth_alignment(chunk_id, layers)
        # The mapper reads the latest window from memory and older ones from disk.
        self._latest = chunk_id, output, layers or {}

    def load_window_metadata(self, chunk_id):
        return self._metadata(self.window_dir(chunk_id) / "metadata.json")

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
        with NamedTemporaryFile(dir=target, delete=False) as handle:
            staged = Path(handle.name)
        try:
            self._save_archive(staged, values, list(values), "depth_log_scales")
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
        # Corrected samples use the depth solver's latest coefficients on disk.
        recent = self._latest
        if not apply_depth_alignment and recent is not None and recent[0] == chunk_id:
            _, output, layers = recent
            depth, intrinsics, poses = (
                output.depth,
                output.intrinsics,
                output.local_poses,
            )
            confidence = output.depth_confidence
        else:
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

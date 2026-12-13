"""Streaming map state shared by local, keyframe, and loop updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vggt_long_plus_plus.chunks.trajectory import scaled_window_transforms
from vggt_long_plus_plus.geometry.affine_alignment import (
    CalibratedChunk,
    CalibrationGraph,
    aligned_camera,
    calibration_affine,
)
from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.sim3 import Sim3


@dataclass(frozen=True)
class MapWindow:
    calibration: CalibratedChunk
    local_poses: dict[int, np.ndarray]
    adjacent: Sim3 | None = None


@dataclass(frozen=True)
class GeometrySnapshot:
    world: np.ndarray
    centers: np.ndarray


class GeometryAlignment:
    """Maintain window transforms and camera calibration on the graph thread."""

    def __init__(self, windows, owners, config):
        self.windows, self.owners = windows, owners
        alignment = config.get("alignment", {})
        self.calibration = CalibrationGraph() if alignment.get("calibration") else None
        self.local, self.camera_poses, self.transforms = {}, {}, {}
        self.registrations = {}
        self.affine = {}
        self.world = np.empty((len(windows), 4, 4))
        self._centers = np.empty((len(windows), 3))
        self._world_updates = {}
        self.pending_calibration, self.pending_windows = set(), set()
        self._calibration_global_pending = False

    @staticmethod
    def prepare_local(window, output, adjacent=None):
        """Copy local camera estimates for the graph worker."""
        return MapWindow(
            CalibratedChunk.from_output(("local", window.chunk_id), output),
            {
                f: output.local_poses[f].astype(np.float64, copy=True)
                for f in window.frame_ids
            },
            adjacent,
        )

    def load_local_poses(self, chunk_id, frames):
        poses = self.local[chunk_id].local_poses
        return {f: poses[f] for f in frames}

    def add_calibration(self, window):
        if self.calibration is not None and window is not None:
            self.pending_calibration.update(self.calibration.add(window))
            self._calibration_global_pending = True

    def commit_local(self, window, packet, scales):
        w = window.chunk_id
        self.local[w] = packet
        poses = np.stack([packet.local_poses[f] for f in window.frame_ids])
        poses[:, :3, :3] /= np.cbrt(np.linalg.det(poses[:, :3, :3]))[:, None, None]
        self.camera_poses[w] = poses
        self.affine[w] = np.eye(4)
        if w == 0:
            self.transforms[w] = Sim3.from_matrix(packet.local_poses[0]).inverse()
        else:
            shared = sorted(set(self.windows[w - 1].frame_ids) & set(window.frame_ids))
            registration = camera_registration(
                [packet.local_poses[f] for f in shared],
                [self.local[w - 1].local_poses[f] for f in shared],
                float(np.exp(scales[w] - scales[w - 1])),
                previous=packet.adjacent,
            )
            self.registrations[w - 1, w] = registration
            self.transforms[w] = self.transforms[w - 1].compose(registration)
        self.add_calibration(packet.calibration)
        self.pending_windows.add(w)
        self.update("local")

    def transforms_at_scales(self, scales):
        return scaled_window_transforms(
            self.windows[: len(self.local)],
            scales,
            self.load_local_poses,
            registrations=self.registrations,
        )

    def synchronize(self, transforms, trigger):
        self.transforms = transforms
        self.update(trigger, global_update=True)

    def snapshot(self):
        """Capture one committed map revision on the graph thread."""
        count = len(self.local)
        world = self.world[:count].copy()
        centers = self._centers[:count].copy()
        world.setflags(write=False)
        centers.setflags(write=False)
        return GeometrySnapshot(world, centers)

    def take_world_updates(self):
        """Collect and clear pending window transforms."""
        changes, self._world_updates = self._world_updates, {}
        return changes

    def camera(self, context, frame, transform):
        """Return matching calibration and rigid pose for an aligned camera."""
        packet = self.local[context].calibration
        slot = packet.frame_ids.index(frame)
        return aligned_camera(
            packet.intrinsics[slot], transform @ self.camera_poses[context][slot]
        )

    def update(self, trigger, *, global_update=False):
        if not global_update and not (self.pending_calibration or self.pending_windows):
            return
        active = set(self.local) if global_update else self.pending_windows.copy()
        fit_calibration = self.calibration is not None and (
            self._calibration_global_pending
            if global_update
            else bool(self.pending_calibration)
        )
        if fit_calibration:
            fitted = self.calibration.solve(
                None if global_update else self.pending_calibration
            )
            for (kind, w), value in fitted.items():
                if kind == "local":
                    self.affine[w] = calibration_affine(
                        self.camera_poses[w],
                        self.local[w].calibration.intrinsics,
                        value,
                    )
                    active.add(w)
            if global_update:
                self._calibration_global_pending = False
        for w in sorted(active):
            self.world[w] = self.transforms[w].matrix @ self.affine[w]
            matrix = self.world[w]
            self._centers[w] = (
                np.einsum("ij,j->i", matrix[:3, :3], self.camera_poses[w][0, :3, 3])
                + matrix[:3, 3]
            )
            self._world_updates[w] = matrix
        self.pending_calibration.clear()
        self.pending_windows.clear()

    def publish(self, sequence, output):
        """Write aligned cameras and the camera-to-world trajectory in frame order."""
        poses, intrinsics = {}, {}
        for w, packet in self.local.items():
            for frame in packet.calibration.frame_ids:
                if self.owners[frame] == w:
                    intrinsics[frame], poses[frame] = self.camera(
                        w, frame, self.world[w]
                    )
        frame_ids = sorted(poses)
        matrices = np.stack([poses[f] for f in frame_ids])
        np.savez(
            output / "map_cameras.npz",
            sequence=sequence,
            frame_ids=frame_ids,
            poses=matrices,
            normalized_intrinsics=np.stack([intrinsics[f] for f in frame_ids]),
            owners=[self.owners[f] for f in frame_ids],
            chunk_to_world=self.world[: len(self.local)],
        )
        np.savetxt(
            output / "trajectory.txt",
            matrices[:, :3].reshape(-1, 12),
            fmt="%.9e",
        )

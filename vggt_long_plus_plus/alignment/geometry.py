"""Streaming map state shared by local, keyframe, and loop updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vggt_long_plus_plus.geometry.affine_alignment import (
    CalibratedChunk,
    CalibrationGraph,
    aligned_camera,
    calibration_affine,
)
from vggt_long_plus_plus.geometry.camera_alignment import camera_registration
from vggt_long_plus_plus.geometry.sim3 import Sim3


@dataclass
class MapWindow:
    calibration: CalibratedChunk
    poses: np.ndarray
    adjacent: Sim3 | None = None


@dataclass(frozen=True)
class GeometrySnapshot:
    world: np.ndarray
    centers: np.ndarray


class GeometryAlignment:
    """Maintain window transforms and camera calibration on the graph thread."""

    def __init__(self, windows, config):
        self.windows = windows
        self.calibration = (
            CalibrationGraph() if config["alignment"]["calibration"] else None
        )
        self.local, self.transforms = {}, {}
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
            np.stack([output.local_poses[f] for f in window.frame_ids]),
            adjacent,
        )

    def add_calibration(self, window):
        if self.calibration is not None:
            self.pending_calibration.update(self.calibration.add(window))
            self._calibration_global_pending = True

    def _relative(self, w, scales):
        current = self.local[w]
        scale = float(np.exp(scales[w] - scales[w - 1]))
        if current.adjacent.scale != scale:
            size = len(self.windows[w - 1].next_overlap)
            current.adjacent = camera_registration(
                current.poses[:size],
                self.local[w - 1].poses[-size:],
                scale,
                previous=current.adjacent,
            )
        return current.adjacent

    def commit_local(self, window, packet, scales):
        w = window.chunk_id
        self.local[w] = packet
        self.affine[w] = np.eye(4)
        if w == 0:
            self.origin = Sim3.from_matrix(packet.poses[0]).inverse()
            self.transforms[w] = self.origin
        else:
            self.transforms[w] = self.transforms[w - 1].compose(
                self._relative(w, scales)
            )
        rotations = packet.poses[:, :3, :3]
        rotations /= np.cbrt(np.linalg.det(rotations))[:, None, None]
        self.add_calibration(packet.calibration)
        self.pending_windows.add(w)
        self.update()

    def transforms_at_scales(self, scales):
        """Anchor the first camera and chain the rescaled registrations."""
        transforms = {0: self.origin.rescaled(float(np.exp(scales[0])))}
        for w in range(1, len(self.local)):
            transforms[w] = transforms[w - 1].compose(self._relative(w, scales))
        return transforms

    def synchronize(self, transforms):
        self.transforms = transforms
        self.update(global_update=True)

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
            packet.intrinsics[slot], transform @ self.local[context].poses[slot]
        )

    def update(self, *, global_update=False):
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
                        self.local[w].poses,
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
                np.einsum("ij,j->i", matrix[:3, :3], self.local[w].poses[0, :3, 3])
                + matrix[:3, 3]
            )
            self._world_updates[w] = matrix
        self.pending_calibration.clear()
        self.pending_windows.clear()

    def publish(self, sequence, output):
        """Write aligned cameras and the camera-to-world trajectory in frame order."""
        poses, intrinsics, owners = [], [], []
        for window in self.windows:
            w = window.chunk_id
            for frame in window.owned_ids:
                intrinsic, pose = self.camera(w, frame, self.world[w])
                poses.append(pose)
                intrinsics.append(intrinsic)
                owners.append(w)
        matrices = np.stack(poses)
        np.savez(
            output / "map_cameras.npz",
            sequence=sequence,
            frame_ids=np.arange(len(poses)),
            poses=matrices,
            normalized_intrinsics=np.stack(intrinsics),
            owners=owners,
            chunk_to_world=self.world,
        )
        np.savetxt(
            output / "trajectory.txt",
            matrices[:, :3].reshape(-1, 12),
            fmt="%.9e",
        )

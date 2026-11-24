"""Raw RGB-D references for indoor dataset preparation.

See licenses/README.md for the original loading conventions and terms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class IndoorSource:
    """Read RGB, depth, and camera parameters for one raw indoor sequence."""

    def __init__(self, directory, benchmark):
        self.root = Path(directory)
        self.benchmark = benchmark
        if benchmark == "7scenes":
            self.intrinsics = np.array([525.0, 525.0, 320.0, 240.0])
        else:
            self.poses = np.loadtxt(self.root / "poses.txt", dtype=np.float32).reshape(
                -1, 4, 4
            )
            self.poses[:, :, 1:3] *= -1
            focal = float((self.root / "focal.txt").read_text())
            self.intrinsics = np.array([focal, focal, 320, 240], dtype=np.float32)

    def frame_ids(self):
        if self.benchmark == "nrgbd":
            return range(len(self.poses))
        return [
            int(p.name.split("-")[1].split(".")[0])
            for p in sorted(self.root.glob("frame-*.color.png"))
        ]

    def read_frame(self, frame):
        root = self.root
        if self.benchmark == "7scenes":
            color_path = root / f"frame-{frame:06d}.color.png"
            depth_path = root / f"frame-{frame:06d}.depth.png"
            pose = (
                np.loadtxt(root / f"frame-{frame:06d}.pose.txt")
                .reshape(4, 4)
                .astype(np.float32)
            )
        else:
            color_path = root / "images" / f"img{frame}.png"
            depth_path = root / "depth" / f"depth{frame}.png"
            pose = self.poses[frame]
        with Image.open(color_path) as image:
            rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        with Image.open(depth_path) as image:
            depth = np.asarray(image)
        if self.benchmark == "7scenes":
            from .depth_projection import project_seven_scenes_depth

            depth = project_seven_scenes_depth(depth)
        depth = depth.astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0) / 1000.0
        depth[(depth > 10.0) | (depth < 0.001)] = 0
        return rgb, depth, pose

"""Ordered RGB image streams for reconstruction."""

import re
from dataclasses import dataclass
from pathlib import Path


def image_order(path):
    return [
        int(token) if token.isdigit() else token.casefold()
        for token in re.split(r"(\d+)", path.name)
    ]


@dataclass
class ImageSequence:
    sequence: str
    image_paths: list[Path]

    @classmethod
    def from_directory(cls, path, sequence=None):
        path = Path(path)
        files = (
            p
            for p in path.iterdir()
            if p.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
        )
        return cls(sequence or path.name, sorted(files, key=image_order))

    def __len__(self):
        return len(self.image_paths)

    def frame_path(self, frame):
        return self.image_paths[frame]

    def image_paths_for(self, frames):
        return [str(self.image_paths[f]) for f in frames]


def benchmark_images(benchmark, root, sequence):
    root = Path(root)
    if benchmark == "kitti":
        return ImageSequence.from_directory(
            root / "sequences" / sequence / "image_2", sequence
        )
    directory = root / sequence
    if benchmark == "vbr":
        frames = (directory / "frames.txt").read_text().splitlines()
        return ImageSequence(sequence, [directory / f for f in frames if f])
    images = (
        directory / "images"
        if benchmark == "oxford_spires"
        else directory / "gt" / "rgb"
    )
    return ImageSequence.from_directory(images, sequence)

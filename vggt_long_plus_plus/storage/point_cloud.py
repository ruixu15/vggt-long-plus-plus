"""Streaming binary PLY export with memory bounded by one input chunk."""

from pathlib import Path
from typing import Iterable

import numpy as np

VERTEX_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
    ]
)


def write_ply(path: Path, chunks: Iterable[tuple[np.ndarray, np.ndarray]]) -> int:
    """Write XYZ/RGB chunks, then patch the fixed-width vertex count in place."""
    count = 0
    target = path.with_suffix(path.suffix + ".tmp")
    try:
        with target.open("wb") as handle:
            handle.write(b"ply\nformat binary_little_endian 1.0\nelement vertex ")
            count_offset = handle.tell()
            handle.write(f"{0:<20}\n".encode())
            handle.write(
                b"property float x\nproperty float y\nproperty float z\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                b"end_header\n"
            )
            for xyz, rgb in chunks:
                vertices = np.empty(len(xyz), dtype=VERTEX_DTYPE)
                vertices["x"], vertices["y"], vertices["z"] = xyz.T
                vertices["r"], vertices["g"], vertices["b"] = rgb.T
                vertices.tofile(handle)
                count += len(vertices)
            handle.seek(count_offset)
            handle.write(f"{count:<20}".encode())
        target.replace(path)
    finally:
        target.unlink(missing_ok=True)
    return count

"""Shared RGB frame reader with a byte-limited LRU cache."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Lock

import numpy as np
from PIL import Image


class FrameReader:
    def __init__(self, dataset, *, max_bytes=192 << 20):
        self.dataset = dataset
        self.max_bytes = max_bytes
        self._rgb = OrderedDict()
        self._bytes = 0
        self._lock = Lock()
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="images")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._pool.shutdown(cancel_futures=True)
        self._rgb.clear()
        self._bytes = 0

    def map(self, function, *items):
        return self._pool.map(function, *items)

    def _source(self, frame):
        with self._lock:
            if frame in self._rgb:
                self._rgb.move_to_end(frame)
                return self._rgb[frame]

        with open(self.dataset.frame_path(frame), "rb") as handle:
            encoded = handle.read()
        with Image.open(BytesIO(encoded)) as image:
            rgb = image.convert("RGB")
        # Pillow stores RGB images in four bytes per pixel.
        size = 4 * rgb.width * rgb.height
        with self._lock:
            if size <= self.max_bytes and frame not in self._rgb:
                while self._bytes + size > self.max_bytes:
                    _, old = self._rgb.popitem(last=False)
                    self._bytes -= 4 * old.width * old.height
                self._rgb[frame] = rgb
                self._bytes += size
        return rgb

    def size(self, frame):
        return self._source(frame).size

    def resize(self, frame, size, resample):
        return np.asarray(self._source(frame).resize(size, resample))

    def batch(self, frames, size, resample):
        return np.stack(
            list(self.map(lambda f: self.resize(f, size, resample), frames))
        )

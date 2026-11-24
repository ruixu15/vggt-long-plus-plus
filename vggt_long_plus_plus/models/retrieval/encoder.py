from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO

import numpy as np
import torch
from PIL import Image


class SaladEncoder:
    """Fixed DINOv2/SALAD descriptors for published RGB images."""

    def __init__(self, config):
        self.ckpt_path = config["salad_weights"]
        self.image_size = config.get("image_size", (336, 336))
        self.batch_size = config.get("batch_size", 32)

        self.model = None
        self.device = None
        self.reader = ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="retrieval-images"
        )
        self.prefetch = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="retrieval-batches"
        )

    def _load_image(self, path):
        # Read each compressed file in one pass. Pillow's incremental reads
        # interleave across workers and cause excessive seeks on HDD datasets.
        with open(path, "rb") as handle:
            encoded = handle.read()
        with Image.open(BytesIO(encoded)) as image:
            image = image.convert("RGB").resize(
                (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
            )
            return np.asarray(image)

    @staticmethod
    def _prepare_batch(images):
        # Batch the pointwise CPU work instead of starting a thread team for
        # every image. Keep the same NCHW layout and arithmetic as ToTensor /
        # Normalize so descriptor numerics do not change.
        pixels = np.stack(images).transpose(0, 3, 1, 2).copy()
        batch = torch.from_numpy(pixels).to(dtype=torch.float32).div_(255)
        mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return batch.sub_(mean).div_(std)

    def _load_batch(self, paths):
        images = list(self.reader.map(self._load_image, paths))
        batch = self._prepare_batch(images)
        return batch.pin_memory() if self.device.type == "cuda" else batch

    def load_model(self):
        """Load the backbone and aggregator from the trained SALAD weights."""
        from vggt_long_plus_plus.models.retrieval.vpr_model import VPRModel

        model = VPRModel()
        model.load_state_dict(
            torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        )
        model = model.eval().requires_grad_(False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        print(f"Model loaded: {self.ckpt_path}")

        self.model = model
        self.device = device
        return model, device

    def extract_descriptors(self, paths, inference_lock=None):
        """Encode a batch of dataset-ordered image paths."""
        descriptors = []
        lock = inference_lock if inference_lock is not None else nullcontext()

        pending = self.prefetch.submit(self._load_batch, paths[: self.batch_size])
        for i in range(0, len(paths), self.batch_size):
            batch_tensor = pending.result()
            next_start = i + self.batch_size
            if next_start < len(paths):
                # Prepare one batch ahead while the current batch uses the GPU.
                pending = self.prefetch.submit(
                    self._load_batch, paths[next_start : next_start + self.batch_size]
                )
            # Image decoding and normalization overlap with reconstruction.
            # Keep device work serialized with model updates and other forwards.
            with lock:
                batch_tensor = batch_tensor.to(self.device, non_blocking=True)

                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=self.device.type == "cuda",
                    ),
                ):
                    batch_descriptors = self.model(batch_tensor).cpu()

                del batch_tensor
            descriptors.append(batch_descriptors)

        return torch.cat(descriptors)

    def close(self):
        self.prefetch.shutdown(wait=True, cancel_futures=True)
        self.reader.shutdown(wait=True, cancel_futures=True)
        self.model = None
        self.device = None

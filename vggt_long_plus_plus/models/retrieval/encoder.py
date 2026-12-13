import torch
from PIL import Image


class SaladEncoder:
    """Extract DINOv2/SALAD descriptors for loop retrieval."""

    def __init__(self, config, frames):
        self.frames = frames
        self.ckpt_path = config["salad_weights"]
        self.image_size = config.get("image_size", (336, 336))
        self.batch_size = config.get("batch_size", 32)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()

    @staticmethod
    def _prepare_batch(images):
        pixels = images.transpose(0, 3, 1, 2).copy()
        batch = torch.from_numpy(pixels).to(dtype=torch.float32).div_(255)
        mean = batch.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = batch.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return batch.sub_(mean).div_(std)

    def _load_batch(self, frame_ids):
        images = self.frames.batch(
            frame_ids, self.image_size[::-1], Image.Resampling.BILINEAR
        )
        batch = self._prepare_batch(images)
        return batch.pin_memory() if self.device.type == "cuda" else batch

    def _load_model(self):
        """Load the backbone and aggregator from the trained SALAD weights."""
        from vggt_long_plus_plus.models.retrieval.vpr_model import VPRModel

        with torch.device("meta"):
            model = VPRModel()
        model.load_state_dict(
            torch.load(self.ckpt_path, map_location="cpu", weights_only=True),
            strict=True,
            assign=True,
        )
        return model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def extract_descriptors(self, frame_ids, inference_lock):
        """Encode a batch of dataset-ordered frames."""
        descriptors = []

        for start in range(0, len(frame_ids), self.batch_size):
            batch_tensor = self._load_batch(frame_ids[start : start + self.batch_size])
            with (
                inference_lock,
                torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.device.type == "cuda",
                ),
            ):
                batch_tensor = batch_tensor.to(self.device, non_blocking=True)
                descriptors.append(self.model(batch_tensor).cpu())
            del batch_tensor
        return torch.cat(descriptors)

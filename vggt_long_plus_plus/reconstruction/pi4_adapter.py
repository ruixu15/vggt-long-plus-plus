from __future__ import annotations

import torch

from .chunk_adapter import ChunkAdapter, NetworkOutput, intrinsics_from_points
from .inference import finish_inference_timer, start_inference_timer


class Pi4Adapter(ChunkAdapter):
    """Frozen Pi4 geometry for local, keyframe and loop chunks."""

    patch_size = 16

    def __init__(self, config: dict, image_provider) -> None:
        if config.get("online_adaptation", {}).get("enabled", False):
            raise ValueError("Pi4 requires online_adaptation.enabled: false")
        from pi4 import Pi4

        super().__init__(config, image_provider)
        model = Pi4.from_pretrained(config["model"]["weights"])
        del model.motion_decoder, model.tracker, model.motion_mask
        self.model = model.to(self.device).requires_grad_(False)

    @torch.inference_mode()
    def _run_network(self, images) -> NetworkOutput:
        started = start_inference_timer(self.device)
        prediction = self.model(images.unsqueeze(0))
        prediction["intrinsics"] = intrinsics_from_points(prediction["local_points"])
        scale = prediction["metric_scale"][0]
        prediction["local_points"].mul_(scale)
        prediction["camera_poses"][..., :3, 3].mul_(scale)
        prediction["point_confidence"] = prediction.pop("confidence")
        return NetworkOutput(prediction, finish_inference_timer(self.device, started))

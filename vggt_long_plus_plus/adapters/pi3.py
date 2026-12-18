from __future__ import annotations

from pathlib import Path

import torch

from vggt_long_plus_plus.adaptation.lora import install_lora

from .base import ChunkAdapter, cast_frozen_linears
from .outputs import NetworkOutput, intrinsics_from_points


class Pi3Adapter(ChunkAdapter):
    """Pi3 joint reconstruction with frozen weights and sequence LoRA."""

    patch_size = 14
    metric = False

    def _load_model(self, config):
        from safetensors.torch import load_file

        from vggt_long_plus_plus.models.pi3.models.pi3 import Pi3

        self.head_checkpoint = config["online_adaptation"]["head_checkpoint"]
        self.dtype = self._network_dtype()
        weights = Path(config["model"]["weights"]).expanduser()
        with torch.device("meta"):
            model = Pi3()

        model.load_state_dict(load_file(str(weights)), assign=True)
        model.float()
        cast_frozen_linears(
            (
                model.encoder,
                model.decoder,
                model.point_decoder,
                model.conf_decoder,
                model.camera_decoder,
            ),
            self.dtype,
        )
        return model

    def _install_adaptation(self, config):
        return install_lora(self.model.decoder, config, first_global=1)

    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        enable_grad = gradient_indices is not None
        head_gradient_indices = None
        if enable_grad and self.head_checkpoint:
            head_gradient_indices = torch.tensor(
                gradient_indices, device=self.device, dtype=torch.long
            )
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.device.type == "cuda",
        ):
            features = prepared.encode(images, self.model.encode_images)
            prediction = self.model(
                images.unsqueeze(0),
                image_features=features,
                head_gradient_indices=head_gradient_indices,
                ttu_grad_pruning=enable_grad,
                return_world_points=False,
            )
        points = prediction["local_points"]
        return NetworkOutput(
            camera_poses=prediction["camera_poses"],
            intrinsics=intrinsics_from_points(points),
            depth=points[..., 2],
            confidence=prediction["conf"].detach()[..., 0].float().sigmoid(),
        )

    def _network_dtype(self):
        if self.device.type != "cuda":
            return torch.float32
        major, _ = torch.cuda.get_device_capability(self.device)
        return torch.bfloat16 if major >= 8 else torch.float16

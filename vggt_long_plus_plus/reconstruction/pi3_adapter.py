from __future__ import annotations

from pathlib import Path

import torch

from .chunk_adapter import ChunkAdapter, NetworkOutput, intrinsics_from_points
from .frozen_linear import cache_frozen_linears
from .inference import finish_inference_timer, start_inference_timer
from .lora import install_pi3_lora


class Pi3Adapter(ChunkAdapter):
    """Pi3 joint reconstruction with frozen weights and sequence LoRA."""

    patch_size = 14
    metric = False

    def __init__(self, config: dict, image_provider) -> None:
        super().__init__(config, image_provider)
        self.head_checkpoint = config["online_adaptation"]["head_checkpoint"]
        self._load_model(Path(config["model"]["weights"]))

    def _load_model(self, weights: Path) -> None:
        from safetensors import safe_open

        from vggt_long_plus_plus.models.pi3.models.pi3 import Pi3

        weights = weights.expanduser()
        with torch.device("meta"):
            self.model = Pi3()

        with safe_open(str(weights), framework="pt", device="cpu") as checkpoint:
            state = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
            self.model.load_state_dict(state, strict=True, assign=True)
        del state

        self.model = self.model.float().eval()
        self.model.requires_grad_(False)

        autocast_modules = {
            "encoder",
            "decoder",
            "point_decoder",
            "conf_decoder",
            "camera_decoder",
        }
        # Keep FP32 master weights on the CPU for autocast projections.
        masters = {
            id(layer): (
                layer.weight.detach(),
                None if layer.bias is None else layer.bias.detach(),
            )
            for name, module in self.model.named_children()
            if self.device.type == "cuda" and name in autocast_modules
            for layer in module.modules()
            if isinstance(layer, torch.nn.Linear)
        }
        self.model.to(self.device)
        cache_frozen_linears(self.model, self._network_dtype(), masters=masters)

    def install_adaptation(self, config):
        settings = config["online_adaptation"]
        return install_pi3_lora(
            self.model,
            settings["lora"],
            seed=int(config["system"]["seed"]),
            checkpoint_decoder=settings["activation_checkpoint"],
        )

    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        started = start_inference_timer(self.device)
        enable_grad = gradient_indices is not None
        head_gradient_indices = None
        if enable_grad and self.head_checkpoint:
            head_gradient_indices = torch.tensor(
                gradient_indices, device=self.device, dtype=torch.long
            )
        with (
            torch.inference_mode(mode=not enable_grad),
            torch.autocast(
                device_type=self.device.type,
                dtype=self._network_dtype(),
                enabled=self.device.type == "cuda",
            ),
        ):
            features = prepared.encode(images, self.model.encode_images)
            prediction = self.model(
                images.unsqueeze(0),
                image_features=features,
                head_gradient_indices=head_gradient_indices,
                ttu_grad_pruning=enable_grad,
                return_world_points=False,
            )
            with torch.autocast(device_type=self.device.type, enabled=False):
                prediction["intrinsics"] = intrinsics_from_points(
                    prediction["local_points"]
                )
        wall_time = finish_inference_timer(self.device, started)
        prediction["point_confidence"] = (
            prediction.pop("conf").detach()[..., 0].float().sigmoid()
        )
        return NetworkOutput(prediction, wall_time)

    def _network_dtype(self):
        if self.device.type != "cuda":
            return torch.float32
        major, _ = torch.cuda.get_device_capability(self.device)
        return torch.bfloat16 if major >= 8 else torch.float16

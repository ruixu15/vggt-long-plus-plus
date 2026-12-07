"""Optional π⁴ backbone behind the Pi3Adapter interface (inference only).

π⁴ (https://github.com/yyfz/Pi4) predicts local point maps, camera-to-world poses, a geometry confidence and
one metric scale per input set. Local points and camera translations are converted to π⁴'s metric units,
so every chunk enters alignment in (approximately) metres. Combine with
``alignment.scale.metric_prior_weight`` to keep those per-chunk scales; see configs/pi4.yaml.

Online adaptation is not supported: its LoRA placement is defined on the π³ decoder.
"""

from __future__ import annotations

import math
from pathlib import Path

from .inference import finish_inference_timer, start_inference_timer
from .pi3_adapter import _PI3_AUTO_PIXEL_LIMIT, Pi3Adapter, _Pi3NetworkOutput


class Pi4Adapter(Pi3Adapter):
    """π⁴ joint reconstruction with frozen weights."""

    patch_size = 16

    def __init__(self, config: dict, image_provider) -> None:
        if config.get("online_adaptation", {}).get("enabled", False):
            raise ValueError(
                "model.backbone=pi4 requires online_adaptation.enabled=false"
            )
        super().__init__(config, image_provider)

    def _load_model(self, weights: Path) -> None:
        try:
            from pi4 import Pi4
        except ImportError as error:
            raise ImportError(
                "model.backbone=pi4 needs the pi4 package; see requirements/pi4.txt"
            ) from error

        self.model = Pi4.from_pretrained(str(Path(weights).expanduser()))
        self.model = self.model.float().eval().to(self.device)
        self.model.requires_grad_(False)

    def _target_size(self, width: int, height: int) -> tuple[int, int]:
        patch = self.patch_size
        if self.image_width == -1:
            scale = math.sqrt(_PI3_AUTO_PIXEL_LIMIT / (width * height))
            scaled_width, scaled_height = width * scale, height * scale
        else:
            scaled_width = self.image_width
            scaled_height = height * self.image_width / width
        patch_width = max(1, round(scaled_width / patch))
        patch_height = max(1, round(scaled_height / patch))
        while patch_width * patch_height * patch * patch > _PI3_AUTO_PIXEL_LIMIT:
            if patch_width > 1 and (
                patch_height == 1
                or patch_width / patch_height > scaled_width / scaled_height
            ):
                patch_width -= 1
            elif patch_height > 1:
                patch_height -= 1
        return patch_width * patch, patch_height * patch

    def _run_network(
        self,
        images,
        *,
        enable_grad=False,
        image_features=None,
        started=None,
        head_gradient_indices=None,
    ) -> _Pi3NetworkOutput:
        import torch

        if enable_grad:
            raise RuntimeError("the π⁴ backbone is inference-only")
        batched = images if images.ndim == 5 else images.unsqueeze(0)
        if started is None:
            started = start_inference_timer(self.device)
        with torch.inference_mode():
            raw = self.model(batched.float())
            scale = raw["metric_scale"].float().view(-1, 1, 1, 1, 1)
            poses = raw["camera_poses"].float().clone()
            poses[..., :3, 3] = poses[..., :3, 3] * scale.view(-1, 1, 1)
            probability = raw["confidence"].float().clamp(1e-6, 1 - 1e-6)
            prediction = {
                "local_points": raw["local_points"].float() * scale,
                "camera_poses": poses,
                # Logit, so that the shared sigmoid below returns π⁴'s probability.
                "conf": torch.log(probability / (1 - probability))[..., None],
            }
            with torch.autocast(device_type=self.device.type, enabled=False):
                from vggt_long_plus_plus.models.pi3.utils.geometry import (
                    recover_intrinsic_from_rays_d,
                )

                rays = torch.nn.functional.normalize(prediction["local_points"], dim=-1)
                prediction["intrinsics"] = recover_intrinsic_from_rays_d(
                    rays, force_center_principal_point=False
                ).float()
        wall_time = finish_inference_timer(self.device, started)
        prediction["point_confidence"] = (
            prediction.pop("conf").detach()[..., 0].float().sigmoid()
        )
        return _Pi3NetworkOutput(prediction, wall_time)

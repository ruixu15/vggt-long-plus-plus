from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from vggt_long_plus_plus.geometry.sim3 import Sim3

from .inference import (
    PreparedInference,
    by_frame,
    finish_inference_timer,
    prepare_inference,
    restore_tensor,
    start_inference_timer,
)
from .output import PinholePointMap, ReconstructionOutput

_PI3_AUTO_PIXEL_LIMIT = 255_000


@dataclass(frozen=True)
class _Pi3NetworkOutput:
    prediction: dict
    wall_time_sec: float


class Pi3Adapter:
    """Pi3 joint reconstruction with frozen weights and sequence LoRA."""

    def __init__(
        self,
        config: dict,
        image_provider,
    ) -> None:
        import torch

        self.image_provider = image_provider
        self.device = torch.device(config["system"].get("device", "cuda"))
        self.activation_checkpoint = bool(
            config.get("online_adaptation", {}).get("activation_checkpoint", False)
        )
        self.head_checkpoint = bool(
            config.get("online_adaptation", {}).get("head_checkpoint", False)
        )

        model_cfg = config["model"]
        self.image_width = int(model_cfg.get("image_width", 504))
        self.frame_order_mode = str(
            model_cfg.get("frame_order_mode", "random_shuffle")
        ).lower()
        self._frame_order_seed = int(config["system"].get("seed", 0))
        self._load_model(Path(model_cfg["weights"]))
        from .frame_encoding_cache import FrameEncodingCache

        self.frame_encoding_cache = FrameEncodingCache()

    def _load_model(self, weights: Path) -> None:
        import torch
        from safetensors import safe_open

        from vggt_long_plus_plus.models.pi3.models.pi3 import Pi3

        weights = weights.expanduser()
        # Every parameter/buffer is supplied by the checkpoint. Build only the
        # module structure instead of allocating and randomizing discarded data.
        with torch.device("meta"):
            self.model = Pi3()

        with safe_open(str(weights), framework="pt", device="cpu") as checkpoint:
            state = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
            self.model.load_state_dict(state, strict=True, assign=True)
        del state

        self.model = self.model.float().eval()
        self.model.requires_grad_(False)
        from .frozen_linear import cache_frozen_linears

        autocast_modules = {
            "encoder",
            "decoder",
            "point_decoder",
            "conf_decoder",
            "camera_decoder",
        }
        # Retain CPU storage before module.to replaces parameter data. The large
        # frozen linears need only their autocast copies on the GPU; FP32 heads
        # and normalization parameters keep their ordinary device placement.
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

    def _target_size(self, width: int, height: int) -> tuple[int, int]:
        if self.image_width == -1:
            scale = math.sqrt(_PI3_AUTO_PIXEL_LIMIT / (width * height))
            scaled_width, scaled_height = width * scale, height * scale
        else:
            scaled_width = self.image_width
            scaled_height = height * self.image_width / width
        patch_width = max(1, round(scaled_width / 14))
        patch_height = max(1, round(scaled_height / 14))
        while patch_width * patch_height * 14 * 14 > _PI3_AUTO_PIXEL_LIMIT:
            if patch_width > 1 and (
                patch_height == 1
                or patch_width / patch_height > scaled_width / scaled_height
            ):
                patch_width -= 1
            elif patch_height > 1:
                patch_height -= 1
        return patch_width * 14, patch_height * 14

    def _load_images(self, paths: list[str]):
        import torch

        with Image.open(paths[0]) as first:
            target_size = self._target_size(*first.size)

        def load_image(path):
            with Image.open(path) as source:
                image = source.convert("RGB").resize(
                    target_size, Image.Resampling.LANCZOS
                )
                return np.asarray(image, dtype=np.float32) / 255.0

        with ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="model-images"
        ) as reader:
            arrays = list(reader.map(load_image, paths))
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        return tensor

    def prepare_input(
        self,
        frame_ids: list[int],
        images,
        anchor_frame_id: int,
    ) -> PreparedInference:
        return prepare_inference(
            self.image_provider,
            frame_ids,
            images,
            anchor_frame_id,
            self._load_images,
            self.device,
            frame_order_mode=self.frame_order_mode,
            # Seed each window's permutation from its identity and the run seed.
            rng=np.random.default_rng(
                np.random.SeedSequence(
                    [self._frame_order_seed, len(frame_ids), *frame_ids]
                )
            ),
        )

    def forward_prepared(
        self,
        prepared: PreparedInference,
    ) -> ReconstructionOutput:
        """Independent inference for keyframe and loop chunks."""
        import torch

        tensor = prepared.images.to(
            self.device, non_blocking=prepared.images.is_pinned()
        )
        network = self._run_network(tensor)
        with torch.no_grad():
            output = self._build_output(
                list(prepared.frame_ids),
                prepared.anchor_frame_id,
                list(prepared.inverse),
                tensor,
                network,
            )
        del network, tensor
        return output

    def forward_pair_prepared_for_update(
        self,
        prepared_a: PreparedInference,
        prepared_b: PreparedInference,
        *,
        gradient_frame_ids=(),
    ):
        """Forward two local chunks with one shared trainable state."""

        import torch

        shared = tuple(sorted(set(prepared_a.frame_ids) & set(prepared_b.frame_ids)))

        def gradient_options(prepared):
            if not self.head_checkpoint:
                return {}
            selected = set(shared) | (set(gradient_frame_ids) & set(prepared.frame_ids))
            return {"gradient_frame_ids": tuple(sorted(selected))}

        images_a = prepared_a.images.to(
            self.device, non_blocking=prepared_a.images.is_pinned()
        )
        images_b = prepared_b.images.to(
            self.device, non_blocking=prepared_b.images.is_pinned()
        )
        network_a = self._run_local_network(
            prepared_a,
            images_a,
            enable_grad=True,
            **gradient_options(prepared_a),
        )

        with torch.no_grad():
            output_a = self._build_output(
                list(prepared_a.frame_ids),
                prepared_a.anchor_frame_id,
                list(prepared_a.inverse),
                images_a,
                network_a,
            )

        network_b = self._run_local_network(
            prepared_b,
            images_b,
            enable_grad=True,
            **gradient_options(prepared_b),
        )
        with torch.no_grad():
            output_b = self._build_output(
                list(prepared_b.frame_ids),
                prepared_b.anchor_frame_id,
                list(prepared_b.inverse),
                images_b,
                network_b,
            )

        prediction_a = self._restore_update_prediction(
            network_a.prediction, prepared_a.inverse
        )
        prediction_b = self._restore_update_prediction(
            network_b.prediction, prepared_b.inverse
        )
        prediction_a["frame_ids"] = tuple(prepared_a.frame_ids)
        prediction_b["frame_ids"] = tuple(prepared_b.frame_ids)
        del images_a, images_b, network_a, network_b
        return prediction_a, prediction_b, output_a, output_b

    @staticmethod
    def _restore_update_prediction(prediction, inverse):
        import torch

        from .consistency import prediction_depth

        indices = torch.as_tensor(
            inverse,
            device=prediction["local_points"].device,
            dtype=torch.long,
        )
        restored = {
            name: prediction[name].index_select(1, indices)
            for name in ("camera_poses", "intrinsics")
        }
        depth = prediction_depth(prediction["local_points"])
        restored["depth_units"] = depth["depth_units"].index_select(1, indices)
        restored["image_size"] = depth["image_size"]
        restored["point_confidence"] = prediction["point_confidence"].index_select(
            1, indices
        )
        return restored

    def _run_local_network(
        self,
        prepared,
        images,
        *,
        enable_grad=False,
        gradient_frame_ids=None,
    ):
        import torch

        frame_ids = [None] * len(prepared.frame_ids)
        for frame_id, index in zip(prepared.frame_ids, prepared.inverse, strict=True):
            frame_ids[index] = frame_id
        started = start_inference_timer(self.device)
        gradient_options = {}
        if gradient_frame_ids is not None:
            positions = dict(zip(prepared.frame_ids, prepared.inverse, strict=True))
            gradient_options["head_gradient_indices"] = torch.tensor(
                [positions[frame] for frame in gradient_frame_ids],
                device=self.device,
                dtype=torch.long,
            )
        # Regular detached tensors support the trainable decoder's backward pass.
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self._network_dtype(),
                enabled=self.device.type == "cuda",
            ),
        ):
            features, _ = self.frame_encoding_cache.encode(
                frame_ids, images, self.model.encode_images
            )
        return self._run_network(
            images,
            enable_grad=enable_grad,
            image_features=features,
            started=started,
            **gradient_options,
        )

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

        batched = images if images.ndim == 5 else images.unsqueeze(0)
        if started is None:
            started = start_inference_timer(self.device)
        image_options = {
            "image_features": image_features,
            "return_world_points": False,
        }
        if head_gradient_indices is not None:
            image_options["head_gradient_indices"] = head_gradient_indices
        with (
            torch.inference_mode(mode=not enable_grad),
            torch.autocast(
                device_type=self.device.type,
                dtype=self._network_dtype(),
                enabled=self.device.type == "cuda",
            ),
        ):
            if enable_grad and self.activation_checkpoint:
                from torch.utils.checkpoint import checkpoint

                prediction = checkpoint(
                    self.model,
                    batched,
                    use_reentrant=False,
                    ttu_grad_pruning=True,
                    **image_options,
                )
            else:
                prediction = self.model(
                    batched,
                    ttu_grad_pruning=enable_grad,
                    **image_options,
                )
            # One per-image fit serves publication and differentiable residuals.
            with torch.autocast(device_type=self.device.type, enabled=False):
                rays = torch.nn.functional.normalize(
                    prediction["local_points"].float(), dim=-1
                )
                from vggt_long_plus_plus.models.pi3.utils.geometry import (
                    recover_intrinsic_from_rays_d,
                )

                prediction["intrinsics"] = recover_intrinsic_from_rays_d(
                    rays,
                    force_center_principal_point=False,
                ).float()
        wall_time = finish_inference_timer(self.device, started)
        prediction["point_confidence"] = (
            prediction.pop("conf").detach()[..., 0].float().sigmoid()
        )
        return _Pi3NetworkOutput(prediction, wall_time)

    def _network_dtype(self):
        import torch

        if self.device.type != "cuda":
            return torch.float32
        major, _ = torch.cuda.get_device_capability(self.device)
        return torch.bfloat16 if major >= 8 else torch.float16

    def _build_output(
        self,
        frame_ids: list[int],
        anchor_frame_id: int,
        inverse: list[int],
        images,
        network: _Pi3NetworkOutput,
    ) -> ReconstructionOutput:
        prediction = network.prediction
        local_points = prediction["local_points"].float()
        poses = prediction["camera_poses"].float()
        confidence = prediction["point_confidence"]
        intrinsics = prediction["intrinsics"]
        pose_list = restore_tensor(poses[0], inverse)
        intrinsic_list = np.asarray(restore_tensor(intrinsics[0], inverse))
        depth_list = restore_tensor(local_points[0, ..., 2], inverse)
        confidence_list = restore_tensor(confidence[0], inverse)
        local_poses = {
            frame_id: Sim3.from_matrix(pose).matrix
            for frame_id, pose in zip(frame_ids, pose_list, strict=True)
        }

        intrinsics_by_frame = by_frame(frame_ids, intrinsic_list)
        depth_by_frame = by_frame(frame_ids, depth_list)
        confidence_by_frame = by_frame(frame_ids, confidence_list)
        point_map = PinholePointMap(depth_by_frame, intrinsics_by_frame, local_poses)
        return ReconstructionOutput(
            frame_ids=frame_ids,
            anchor_frame_id=anchor_frame_id,
            local_poses=local_poses,
            intrinsics=intrinsics_by_frame,
            depth=depth_by_frame,
            depth_confidence=confidence_by_frame,
            point_map=point_map,
            point_confidence=confidence_by_frame,
            wall_time_sec=network.wall_time_sec,
            image_size=(int(images.shape[-2]), int(images.shape[-1])),
        )

    def forward(
        self,
        frame_ids: list[int],
        images,
        anchor_frame_id: int,
    ) -> ReconstructionOutput:
        return self.forward_prepared(
            self.prepare_input(frame_ids, images, anchor_frame_id),
        )

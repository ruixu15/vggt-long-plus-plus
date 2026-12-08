from __future__ import annotations

from pathlib import Path

from .chunk_adapter import ChunkAdapter, NetworkOutput, intrinsics_from_points
from .inference import PreparedInference, finish_inference_timer, start_inference_timer


class Pi3Adapter(ChunkAdapter):
    """Pi3 joint reconstruction with frozen weights and sequence LoRA."""

    patch_size = 14

    def __init__(self, config: dict, image_provider) -> None:
        from .frame_encoding_cache import FrameEncodingCache

        super().__init__(config, image_provider)
        self.head_checkpoint = bool(
            config.get("online_adaptation", {}).get("head_checkpoint", False)
        )
        self._load_model(Path(config["model"]["weights"]))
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
            output_a = self._build_output(prepared_a, network_a)

        network_b = self._run_local_network(
            prepared_b,
            images_b,
            enable_grad=True,
            **gradient_options(prepared_b),
        )
        with torch.no_grad():
            output_b = self._build_output(prepared_b, network_b)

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
    ) -> NetworkOutput:
        import torch

        batched = images if images.ndim == 5 else images.unsqueeze(0)
        if started is None:
            started = start_inference_timer(self.device)
        with (
            torch.inference_mode(mode=not enable_grad),
            torch.autocast(
                device_type=self.device.type,
                dtype=self._network_dtype(),
                enabled=self.device.type == "cuda",
            ),
        ):
            prediction = self.model(
                batched,
                image_features=image_features,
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
        import torch

        if self.device.type != "cuda":
            return torch.float32
        major, _ = torch.cuda.get_device_capability(self.device)
        return torch.bfloat16 if major >= 8 else torch.float16

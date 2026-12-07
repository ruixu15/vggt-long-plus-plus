from __future__ import annotations

from torch.optim import AdamW

from vggt_long_plus_plus.reconstruction.consistency import consistency_loss
from vggt_long_plus_plus.reconstruction.lora import (
    LoRAState,
    install_pi3_lora,
)
from vggt_long_plus_plus.reconstruction.numerics import online_adaptation_backward


class CameraGuidedAdaptation:
    def __init__(self, adapter, config: dict, *, image_features) -> None:
        self.adapter = adapter
        self.config = config["online_adaptation"]
        self.epipolar_weight = float(self.config["loss"].get("lambda_epipolar", 0.0))
        if self.epipolar_weight:
            from vggt_long_plus_plus.reconstruction.image_matching import (
                ImageMatcher,
                ImageMatchingConfig,
            )

            self.image_matching_config = ImageMatchingConfig(
                **config.get("image_matching", {})
            )
            self.image_matcher = ImageMatcher(adapter.device, image_features)
        checkpoint = self.config.get("activation_checkpoint", False)
        if checkpoint not in (False, True, "decoder"):
            raise ValueError("activation_checkpoint must be true or false")
        optimizer = self.config["optimizer"]
        layers = install_pi3_lora(
            adapter.model,
            self.config["lora"],
            seed=int(config["system"]["seed"]),
            checkpoint_decoder=bool(checkpoint),
        )
        self.lora_state = LoRAState(tuple(layers))
        self.optimizer = AdamW(
            [
                parameter
                for layer in layers
                for parameter in (layer.lora_a, layer.lora_b)
            ],
            lr=float(optimizer["learning_rate"]),
            weight_decay=float(optimizer["weight_decay"]),
            betas=(float(optimizer["beta1"]), float(optimizer["beta2"])),
        )

    def prepare_image_matches(self, prepared_a, prepared_b):
        if self.epipolar_weight:
            from vggt_long_plus_plus.reconstruction.image_matching import (
                observation_pairs,
            )

            pairs = observation_pairs(
                prepared_a.frame_ids, prepared_b.frame_ids, self.image_matching_config
            )
            return self.image_matcher.prepare((prepared_a, prepared_b), pairs)
        return None

    def adapt_pair(
        self,
        prepared_a,
        prepared_b,
        overlap,
        *,
        image_matches,
    ):

        self.optimizer.zero_grad(set_to_none=True)
        options = {}
        if self.epipolar_weight:
            correspondences = self.image_matcher.to_device(image_matches)
            options["gradient_frame_ids"] = tuple(
                sorted(
                    {
                        frame
                        for first, second, source, _ in correspondences
                        if len(source)
                        for frame in (first, second)
                    }
                )
            )
        predictions = self.adapter.forward_pair_prepared_for_update(
            prepared_a, prepared_b, **options
        )
        prediction_a, prediction_b, output_a, output_b = predictions
        loss = consistency_loss(
            prediction_a, prediction_b, overlap, self.config["loss"]
        )
        if self.epipolar_weight:
            loss = self._add_image_observations(
                loss, prediction_a, prediction_b, correspondences
            )
        online_adaptation_backward(loss)
        self.optimizer.step()
        self.lora_state.version += 1
        self.lora_state.stream_position = max(prediction_b["frame_ids"])
        return output_a, output_b

    def _add_image_observations(
        self, loss, prediction_a, prediction_b, correspondences
    ):
        from vggt_long_plus_plus.reconstruction.epipolar import image_epipolar_loss

        image_loss = image_epipolar_loss(
            (prediction_a, prediction_b),
            correspondences,
            pixel_delta=float(self.config["loss"].get("epipolar_huber_delta_px", 1.0)),
            motion_threshold=float(
                self.config["loss"].get("epipolar_motion_threshold", 0.01)
            ),
            confidence_threshold_ratio=float(
                self.image_matching_config.confidence_threshold_ratio
            ),
        )
        return loss + self.epipolar_weight * image_loss

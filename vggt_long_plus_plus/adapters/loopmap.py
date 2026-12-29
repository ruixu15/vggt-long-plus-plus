from __future__ import annotations

from pathlib import Path

import torch

from vggt_long_plus_plus.adaptation.corrections import (
    checkpoint_block,
    install_register_offset,
)

from .base import ChunkAdapter, cast_frozen_linears
from .outputs import NetworkOutput


class LoopMapAdapter(ChunkAdapter):
    """LoopMap with a shared register offset and window-local refinement."""

    patch_size = 16
    metric = False

    def _load_model(self, config):
        from loopmap import AdaptiveStoppingConfig, LoopMap
        from loopmap.models._device import device_compute_dtype
        from safetensors.torch import load_file

        self.policies = {
            kind: AdaptiveStoppingConfig()
            if steps == "adaptive"
            else AdaptiveStoppingConfig(max_steps=steps, cutoff=0.0)
            for kind, steps in config["model"]["iterations"].items()
        }
        model = LoopMap()
        state = load_file(str(Path(config["model"]["weights"]).expanduser()))
        head = model.dense_head
        head.proj = torch.nn.Conv2d(
            head.proj.in_channels, 2 * head.proj.out_channels, 1, device="meta"
        )
        # DenseHead exponentiates both channels. The second yields exp(-logit).
        for name in ("weight", "bias"):
            key = f"dense_head.proj.{name}"
            confidence = state.pop(f"dense_head.proj_conf.{name}")
            state[key] = torch.cat((state[key], -confidence))
        model.load_state_dict(state, assign=True)

        dtype = device_compute_dtype(self.device)
        if dtype is not None:
            cast_frozen_linears((model.image_encoder, model.aggregator), dtype)
        return model

    def _install_adaptation(self, config):
        agg = self.model.aggregator
        if config["online_adaptation"]["activation_checkpoint"]:
            for blocks in (agg.frame_blocks, agg.inter_frame_blocks):
                for i, block in enumerate(blocks):
                    blocks[i] = checkpoint_block(block)
        return install_register_offset(self.model, "register_token")

    def _encode_images(self, images):
        return self.model.image_encoder(images.unsqueeze(0))

    def _window_inputs(self, prepared, images):
        from loopmap.models.loopmap import LatentReplayInputs

        # The reference view changes across overlapping windows.
        prefix = self.model.special_tokens(1, len(images))
        patches = prepared.encode(images, self._encode_images)
        return LatentReplayInputs(torch.cat((prefix, patches), dim=1).unsqueeze(0))

    def _refine(self, batch, inputs, policy, updating):
        from loopmap.models.adaptive_stopping import AdaptiveStopping

        stopping = AdaptiveStopping(policy, 1, batch.device) if policy.cutoff else None
        steps = policy.max_steps
        latent = None
        for step in range(1, steps + 1):
            last = step == steps
            endpoint = stopping.can_be_endpoint(step, steps) if stopping else last
            with torch.set_grad_enabled(updating and endpoint):
                layers, start, latent = self.model.refine_latent_once(
                    batch, inputs, latent
                )
            latent = latent.detach()
            if last or (stopping and stopping.update(latent, start, step)):
                return layers, start
            del layers

    def _run_network(self, prepared, images, gradient_indices=None) -> NetworkOutput:
        from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera

        batch = images.unsqueeze(0)
        layers, start = self._refine(
            batch,
            self._window_inputs(prepared, images),
            self.policies[prepared.kind],
            gradient_indices is not None,
        )
        camera_tokens = layers[-1][:, :, :start].contiguous()
        pose = self.model.camera_head([camera_tokens], patch_token_start=start)
        with torch.no_grad():
            depth, inverse_odds = self.model.dense_head(
                layers, images=batch, patch_token_start=start
            ).unbind(-1)
        extrinsics, intrinsics = encoding_to_camera(pose, images.shape[-2:])
        poses = closed_form_inverse_se3(extrinsics[0])
        return NetworkOutput(
            camera_poses=poses.unsqueeze(0),
            intrinsics=intrinsics,
            depth=depth,
            confidence=(1 + inverse_odds).reciprocal(),
        )

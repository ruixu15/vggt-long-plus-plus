"""DA3 Nested geometry and metric depth."""

from __future__ import annotations

import torch
from accelerate import init_empty_weights
from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.model.dpt import DPT
from depth_anything_3.model.utils.head_utils import custom_interpolate
from safetensors import safe_open


class DepthHead(DPT):
    """Decode the DualDPT depth branch in its native token layout."""

    @torch.no_grad()
    def _forward_impl(self, feats, height, width, patch_start_idx):
        grid = height // self.patch_size, width // self.patch_size
        pyramid = []
        for tokens, project, resize in zip(
            feats, self.projects, self.resize_layers, strict=True
        ):
            x = self.norm(tokens[:, patch_start_idx:])
            x = x.transpose(1, 2).reshape(len(x), x.shape[-1], *grid)
            pyramid.append(resize(self._add_pos_embed(project(x), width, height)))

        features = self.scratch.output_conv1(self._fuse(pyramid))
        features = custom_interpolate(features, (height, width))
        features = self._add_pos_embed(features, width, height)
        depth, confidence = self.scratch.output_conv2(features).unbind(1)
        return {"depth": depth.exp(), "depth_conf": confidence.exp() + 1}


def load_model(weights):
    config = load_config("depth_anything_3.configs.da3nested-giant-large")
    view = config.anyview
    view.gs_head = view.gs_adapter = None
    view.head["__object__"].update(path=__name__, name=DepthHead.__name__)
    view.head.update(norm_type="layer", use_sky_head=False)
    with init_empty_weights(include_buffers=False):
        model = create_object(config)
        del model.da3.cam_enc
    with safe_open(weights, framework="pt") as checkpoint:
        model.load_state_dict(
            {k: checkpoint.get_tensor(f"model.{k}") for k in model.state_dict()},
            assign=True,
        )
    return model

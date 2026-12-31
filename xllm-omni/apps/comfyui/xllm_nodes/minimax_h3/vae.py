# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
"""Load the native H3 video VAE without changing ComfyUI device policy."""

from types import MethodType
from typing import Any

import torch
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy.ops import disable_weight_init
from comfy.sd import VAE
from nodes import VAELoader


def load_video_vae(vae_name: str) -> VAE:
    vae = VAELoader().load_vae(vae_name)[0]
    if not isinstance(vae.first_stage_model, MiniMaxH3VideoVAE):
        raise ValueError("Expected a MiniMax-H3 video VAE")
    module_cast = getattr(torch.nn.Module, "cast_weight", None)
    if getattr(module_cast, "__module__", None) == "torch_npu.utils._module":
        # torch_npu placement and Comfy RMSNorm share a method name. Limit dispatch to this VAE.
        def _cast_weight(self: torch.nn.Module, input: Any) -> Any:
            if input is None or isinstance(input, torch.device):
                return module_cast(self, input)
            return type(self).cast_weight(self, input)

        for layer in vae.first_stage_model.modules():
            if isinstance(layer, disable_weight_init.RMSNorm):
                layer.cast_weight = MethodType(_cast_weight, layer)
    return vae

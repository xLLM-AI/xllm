# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Use xLLM's FLUX.1 transformer for ComfyUI sampler predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from weakref import ref

import torch
from comfy import model_management, supported_models
from comfy.ldm.common_dit import pad_to_patch_size
from comfy.model_patcher import ModelPatcher
from einops import rearrange

from ..integrated.base import IntegratedDiT
from ..integrated.checkpoint import Checkpoint


class FluxDiT(IntegratedDiT):
    dtype = torch.bfloat16
    patch_size = 2
    owner: ref[ModelPatcher] | None = None

    def __init__(self, directory: Path, device: torch.device) -> None:
        super().__init__()
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("_class_name") != "FluxTransformer2DModel" or config.get("quantization_config"):
            raise ValueError("Expected an unquantized FLUX.1-dev transformer")
        self.checkpoint = Checkpoint(directory)
        self.device = device
        self.backend = ()

    def load(self) -> None:
        from xllm_omni.python.dit.models.transformers.flux import load_transformer

        with self.checkpoint.open(self.check_interrupt) as shards:
            transformer = load_transformer(str(self.checkpoint.directory), shards, self.device, in_channels=64)
        # The patcher must not move or patch xLLM's fused weights as a ComfyUI submodule.
        self.backend = (transformer.eval(),)

    def unload(self) -> None:
        self.backend = ()

    def validate_inputs(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> None:
        if x.shape[:2] != (1, 16) or timestep.numel() != 1:
            raise ValueError("xLLM FLUX.1-dev requires one latent image per call. Use batch size 1 and CFG 1.")
        if any(
            conditions.get(key) is not None
            for key in ("control", "ref_latents", "attention_mask", "view_grid", "token_keep")
        ):
            raise ValueError("xLLM FLUX.1-dev supports text conditioning only")
        options = conditions.get("transformer_options", {})
        if any(options.get(key) for key in ("rope_options", "patches", "patches_replace")):
            raise ValueError("xLLM FLUX.1-dev does not support RoPE overrides or transformer patches")
        if conditions.get("guidance") is None:
            raise ValueError("Connect FluxGuidance to the positive conditioning")

    def forward_step(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> torch.Tensor:
        context = conditions["context"].to(self.dtype)
        pooled = conditions["y"].to(self.dtype)
        guidance = conditions["guidance"]
        height, width = x.shape[-2:]
        padded = pad_to_patch_size(x)
        rows, cols = padded.shape[-2] // 2, padded.shape[-1] // 2
        latents = rearrange(padded, "b c (h p) (w q) -> b (h w) (c p q)", p=2, q=2)
        text_ids = torch.zeros((context.shape[1], 3), device=x.device)
        image_ids = torch.zeros((rows, cols, 3), device=x.device)
        image_ids[:, :, 1] = torch.arange(rows, device=x.device)[:, None]
        image_ids[:, :, 2] = torch.arange(cols, device=x.device)
        (transformer,) = self.backend
        condition = transformer.prepare_condition(context, text_ids, image_ids.flatten(0, 1))
        # ComfyUI passes normalized flow time. xLLM takes scheduler timesteps in [0, 1000].
        times = timestep.float().reshape(1) * 1000
        step = next(transformer.step_conditions(times, pooled, guidance.to(self.dtype).reshape(1)))
        prediction = transformer(latents.to(self.dtype), condition, step)
        velocity = rearrange(prediction, "b (h w) (c p q) -> b c (h p) (w q)", h=rows, w=cols, p=2, q=2)
        return velocity[:, :, :height, :width].to(x.dtype)


class _FluxModelPatcher(ModelPatcher):
    # The fused weights are external to ComfyUI's module tree.
    def loaded_size(self) -> int:
        return self.model_size() if self.model.diffusion_model.backend else 0

    def pre_run(self) -> None:
        self.model.diffusion_model.owner = ref(self)
        super().pre_run()

    def detach(self, unpatch_all: bool = True) -> torch.nn.Module:
        # Clones share the DiT. Keep it through sampling cleanup and handoffs.
        adapter = self.model.diffusion_model
        if unpatch_all and (adapter.owner is None or adapter.owner() in (None, self)):
            adapter.close()
        return super().detach(unpatch_all)


def load_model(directory: Path) -> ModelPatcher:
    device = model_management.get_torch_device()
    if device.type != "npu":
        raise ValueError("Integrated FLUX.1-dev requires an Ascend NPU. Use xLLM Server for remote generation.")
    adapter = FluxDiT(directory, device)
    config = supported_models.Flux({"disable_unet_model_creation": True, "in_channels": 16, "out_channels": 16})
    model = config.get_model({}, device=device)
    model.diffusion_model = adapter.eval()
    return _FluxModelPatcher(
        model,
        load_device=device,
        offload_device=model_management.unet_offload_device(),
        size=adapter.checkpoint.size,
    )

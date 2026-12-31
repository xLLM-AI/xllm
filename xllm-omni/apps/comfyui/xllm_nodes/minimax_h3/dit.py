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

"""MiniMax-H3 joint audio/video text-to-video adapter."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from comfy import model_management, supported_models
from comfy.ldm import common_dit
from comfy.ldm.minimax import model as h3
from comfy.model_patcher import ModelPatcher

from xllm_omni.python.dit.models.transformers.minimax_h3 import MiniMaxH3Denoiser, PackedConditioning, PackedLayout

from ..integrated.base import IntegratedDiT, bind_model, single_device_parallel
from ..integrated.checkpoint import Checkpoint


@dataclass
class _Session:
    # Keep xLLM weights outside the module tree traversed by ModelPatcher.
    denoiser: MiniMaxH3Denoiser
    source: h3.PackedLayout | None = None
    packed: tuple[PackedConditioning, torch.Tensor] | None = None

    def condition(self, context: torch.Tensor, payload: dict[str, Any]) -> tuple[PackedConditioning, torch.Tensor]:
        source = payload["layout"]
        if source is self.source and self.packed is not None:
            conditioning, times = self.packed
            return replace(conditioning, text=context), times
        (_, text_end, _), (_, audio_end, _), _ = source.segments
        device = context.device
        indices = torch.arange(source.seq_len, device=device)
        tags = torch.zeros_like(indices)
        text_tags = payload.get("text_token_tags")
        tags[:text_end] = 1 if text_tags is None else text_tags.flatten().to(device)
        tags[text_end:audio_end] = 2
        times = torch.zeros_like(indices)
        times[text_end:audio_end] = 1
        layout = PackedLayout(
            positions=source.position_ids.to(device=device, dtype=torch.float32),
            tags=tags,
            video_indices=indices[audio_end:],
            audio_indices=indices[text_end:audio_end],
            text_indices=indices[:text_end],
            timestep_indices=None,
            text_audio_video_order=True,
        )
        self.source = source
        self.packed = self.denoiser.pack_conditioning(context, layout), times
        return self.packed


class _H3DiT(IntegratedDiT):
    dtype = torch.float32
    patch_size = (1, 2, 2)

    def __init__(self, checkpoint: Checkpoint, device: torch.device, cpu_offload_blocks: int) -> None:
        super().__init__()
        self._checkpoint = checkpoint
        self._device = device
        self._cpu_offload_blocks = cpu_offload_blocks
        self._session: _Session | None = None

    def load(self) -> None:
        with self._checkpoint.open(self.check_interrupt) as shards:
            denoiser = MiniMaxH3Denoiser(
                str(self._checkpoint.directory),
                shards,
                self._device,
                *single_device_parallel(),
                cpu_offload_blocks=self._cpu_offload_blocks,
            )
        self._session = _Session(denoiser.eval())

    def unload(self) -> None:
        self._session = None

    def preprocess_text_embeds(self, text_states: torch.Tensor) -> torch.Tensor:
        with self.execution():
            assert self._session is not None
            return self._session.denoiser.refine_text(text_states)

    def forward_step(self, x: list[torch.Tensor], timestep: torch.Tensor, **conditions: Any) -> list[torch.Tensor]:
        payload = conditions["minimax_payload"]
        options = conditions["transformer_options"]
        if (
            payload.get("keyframes")
            or payload.get("refs")
            or any(conditions.get(key) is not None for key in ("control", "denoise_mask", "audio_denoise_mask"))
            or options.get("patches")
            or options.get("patches_replace")
        ):
            raise ValueError("Integrated H3 supports text-to-video without controls, patches or masks")
        if not isinstance(x, (tuple, list)) or len(x) != 2 or x[0].shape[0] != 1:
            raise ValueError("Integrated H3 requires one joint video/audio sample")
        video, audio = x
        context = conditions["context"].to(torch.bfloat16)
        padded = common_dit.pad_to_patch_size(video, self.patch_size)
        t, h, w = padded.shape[2:]
        if payload["layout"].signature != (context.shape[1], t, h, w, audio.shape[-1]):
            raise ValueError("Integrated H3 requires a full audio/video layout")
        assert self._session is not None
        conditioning, indices = self._session.condition(context, payload)
        shift_v = options.get("minimax_h3_sigma_shift_video", 12.0)
        shift_a = options.get("minimax_h3_sigma_shift_audio", 3.0)
        sigma_v = (timestep.flatten()[0] / 1000).clamp(min=1e-6)
        sigma_a = h3.time_shift_sigma(sigma_v, shift_v, shift_a)
        scale = payload["audio_scale"]
        if scale != 1.0:
            audio = audio * (sigma_a / sigma_v)

        # Direct stream indexing avoids sorting and synchronizing the device.
        times = torch.stack((1 - sigma_v, 1 - sigma_a))
        v, a = self._session.denoiser(
            h3.patchify_video(padded).unsqueeze(0), h3.pack_audio(audio).unsqueeze(0), times, indices, conditioning
        )
        velocity_v = -h3.unpatchify_video(v[0], t, h // 2, w // 2)[:, :, :, : video.size(3), : video.size(4)]
        velocity_a = -h3.unpack_audio(a[0])
        if scale != 1.0:
            # Convert the native velocity to ComfyUI's carried audio variable.
            velocity_a = (1 - scale) * audio + (1 + (scale - 1) * sigma_a) * velocity_a
        return [velocity_v, velocity_a]


def load_model(path: Path, cpu_offload_blocks: int) -> ModelPatcher:
    metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (
        metadata.get("_class_name") != "MiniMaxH3Transformer3DModel"
        or metadata.get("quantization_config")
        or any(path.glob("*quant*.json"))
    ):
        raise ValueError(f"Expected an unquantized MiniMax-H3 Diffusers transformer in {path}")
    device = model_management.get_torch_device()
    if device.type not in ("cpu", "npu", "privateuseone"):
        raise ValueError("Integrated H3 requires Ascend or CPU")
    config = supported_models.MiniMaxH3({"disable_unet_model_creation": True})
    model = config.get_model({}, device=device)
    # The empty shell has no parameters. Report checkpoint bytes so ComfyUI
    # evicts the text encoder before the adapter starts its own transfers.
    checkpoint = Checkpoint(path)
    patcher = ModelPatcher(
        model, load_device=device, offload_device=model_management.unet_offload_device(), size=checkpoint.size
    )
    return bind_model(patcher, _H3DiT(checkpoint, device, cpu_offload_blocks))

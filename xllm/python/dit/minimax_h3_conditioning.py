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
# ==============================================================================

"""Prepare MiniMax-H3 text and visual conditioning outside the DiT workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3AutoBeforeEncodeStep,
    MiniMaxH3AutoTextEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.minimax_h3.references import (
    MiniMaxH3AudioReference,
    MiniMaxH3ImageReference,
    MiniMaxH3Reference,
    MiniMaxH3VideoReference,
)
from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

DecodedMedia = list[tuple[str, torch.Tensor, dict[str, Any]]]


class _ConditioningPipeline(MiniMaxH3ModularPipeline):
    # The encoder checks the padded VAE canvas. The worker delivers only the
    # requested frames, including for 15 s (360 frames in a 362-frame canvas).
    min_duration = 4.0
    max_duration = 362 / 24


class _ConditioningBlocks(SequentialPipelineBlocks):
    model_name = "minimax-h3"
    block_classes = [MiniMaxH3AutoBeforeEncodeStep, MiniMaxH3AutoTextEncoderStep]
    block_names = ["before_encode", "text_encoder"]


def _references(media: DecodedMedia) -> list[MiniMaxH3Reference]:
    references: list[MiniMaxH3Reference] = []
    for index, (name, tensor, params) in enumerate(media):
        if name == "image":
            references.append(MiniMaxH3ImageReference(image=tensor))
        elif name == "prompt_audio":
            references.append(MiniMaxH3AudioReference(audio=tensor, sample_rate=32000))
        elif name == "prompt_video":
            # Native decoding places the selected soundtrack immediately after its video.
            audio = (
                media[index + 1][1]
                if index + 1 < len(media) and media[index + 1][0] == "prompt_audio_in_video"
                else None
            )
            references.append(
                MiniMaxH3VideoReference(
                    frames=tensor,
                    fps=params["prompt_video_fps"],
                    audio=audio,
                    sample_rate=32000 if audio is not None else None,
                )
            )
    return references


def _validate_context(model: torch.nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
    # Diffusers calls the inner Qwen model after expanding visual placeholders.
    tokens = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
    if not 0 < tokens.shape[-1] <= model.config.text_config.max_position_embeddings:
        raise ValueError("H3 conditioning exceeds the encoder context")


class MiniMaxH3Conditioner:
    """Keep one Qwen3-VL encoder for both partitions. No DiT or VAE weights are loaded."""

    def __init__(self, model: Path, device: str) -> None:
        if device.split(":")[0] == "npu":
            import torch_npu

            torch_npu.npu.set_device(device)
        self._device = torch.device(device)
        self._pipeline = _ConditioningPipeline(blocks=_ConditioningBlocks())
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            model / "text_encoder", dtype=torch.bfloat16, local_files_only=True
        )
        encoder.model.register_forward_pre_hook(_validate_context, with_kwargs=True)
        # Keep one layer beyond the requested state. The last state is post-normalization.
        del encoder.model.language_model.layers[self._pipeline.text_encoder_layer + 1 :]
        encoder.lm_head = torch.nn.Identity()
        self._pipeline.update_components(
            text_encoder=encoder.eval().to(device),
            tokenizer=Qwen2TokenizerFast.from_pretrained(model / "tokenizer", local_files_only=True),
            processor=Qwen3VLProcessor.from_pretrained(model / "processor", local_files_only=True),
        )

    @torch.inference_mode()
    def encode(
        self, prompt: str, task: str, media: DecodedMedia, width: int, height: int, num_frames: int
    ) -> tuple[torch.Tensor, list[int]]:
        # The encoder thread has its own current device.
        if self._device.type == "npu":
            torch.npu.set_device(self._device)
        inputs: dict[str, Any] = {"prompt": prompt}
        if task == "ref2va":
            inputs.update(references=_references(media), num_frames=num_frames)
        elif media:
            for index, (name, tensor, _) in enumerate(media):
                anchor = "last_image" if index or name == "last_image" else "image"
                inputs[anchor] = Image.fromarray(tensor.permute(1, 2, 0).numpy())
        if media:
            inputs.update(width=width, height=height)
        state = self._pipeline(**inputs)
        # H3 reads hidden_states[50] before final normalization, with one role per row.
        embeds = state.get("prompt_embeds").squeeze(0).cpu().contiguous()
        tags = state.get("text_token_tags").tolist()
        if embeds.dtype != torch.bfloat16 or embeds.shape != (len(tags), 5120):
            raise ValueError("Expected H3 BF16 conditioning with shape [number of tags, 5120]")
        return embeds, tags

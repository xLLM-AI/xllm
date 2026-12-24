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

"""Qwen3.5-family vision tower composed with the Python hybrid decoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch

from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader, StateDictLike
from xllm.python.models.base import MultimodalEmbeddings
from xllm.python.models.qwen3_5 import Qwen3_5ForCausalLM
from xllm.python.models.qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionTransformer


class QwenVisionMixin:
    cfg: Any
    model: Any

    @staticmethod
    def _vision_config(config: dict[str, Any]) -> Qwen3VLVisionConfig:
        vision_config = dict(config)
        vision_config.setdefault("mm_deepstack_visual_indexes", [])
        vision_cfg = Qwen3VLVisionConfig.from_dict(vision_config)
        if vision_cfg.deepstack_visual_indexes:
            raise ValueError("Qwen VLM does not support DeepStack visual indexes")
        if vision_cfg.out_hidden_size != config["hidden_size"]:
            raise ValueError("vision output dimension must match the language model hidden size")
        return vision_cfg

    def _init_vision(self, vision_cfg: Qwen3VLVisionConfig, config: dict[str, Any], device: torch.device) -> None:
        self.image_token_id = int(config.get("image_token_id", 248056))
        self.video_token_id = int(config.get("video_token_id", 248057))
        self.vision_model = Qwen3VLVisionTransformer(vision_cfg, device, ParallelLoadContext.from_config(self.cfg))

    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode image patches or video frames with the shared vision tower."""
        return cast("torch.Tensor", self.vision_model(pixel_values, grid_thw))

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        """Merge the current chunk's visual rows selected by the C++ MM gather."""
        modalities = [(image_embeds, self.image_token_id), (video_embeds, self.video_token_id)]
        visual_rows: list[tuple[torch.Tensor, torch.Tensor]] = []
        for embeds, token_id in modalities:
            if embeds is None:
                continue
            indices = (input_ids == token_id).nonzero().flatten()
            expected_shape = (indices.numel(), self.cfg.hidden_size)
            if tuple(embeds.shape) != expected_shape:
                raise ValueError(f"visual embedding shape {tuple(embeds.shape)} does not match {expected_shape}")
            if expected_shape[0] == 0:
                continue
            visual_rows.append((embeds, indices))

        inputs_embeds = self.model.embed_tokens(input_ids)
        for embeds, indices in visual_rows:
            # Copy whole token rows; elementwise masked_scatter uses AI CPU on Ascend.
            inputs_embeds.index_copy_(0, indices, embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype))
        return MultimodalEmbeddings(inputs_embeds)

    def _load_vision(self, state_dicts: Sequence[StateDictLike]) -> None:
        self.vision_model.load_weights(ScopedWeightLoader(state_dicts, src_prefixes=("model.visual.",)))


class Qwen3_5ForConditionalGeneration(QwenVisionMixin, Qwen3_5ForCausalLM):
    """Qwen3.5 text decoder with the shared Qwen image and video encoder."""

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        vision_cfg = self._vision_config(config)
        super().__init__(config, parallel_config, device)
        self._init_vision(vision_cfg, config, device)

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        self._load_vision(state_dicts)
        super().load_weights(state_dicts)

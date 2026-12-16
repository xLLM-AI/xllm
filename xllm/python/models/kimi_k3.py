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

"""Multimodal adapter to compose with the Kimi K3 text integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from xllm.python.models.base import MultimodalEmbeddings, PyModelBase
from xllm.python.models.kimi_k3_vit import KimiK3VisionModel


class KimiK3ForConditionalGeneration(PyModelBase):
    """Image and video share a placeholder ID, so only scheduled masks identify their rows."""

    accepts_visual_masks = True

    def __init__(
        self,
        config: dict[str, Any],
        parallel_config: dict[str, Any],
        device: torch.device,
        *,
        language_model: PyModelBase | None = None,
    ) -> None:
        super().__init__()
        config = {**config, **parallel_config, "device": device}
        self.tp_rank = parallel_config.get("tp_rank", 0)
        self.tp_size = parallel_config.get("tp_size", 1)
        if language_model is None:
            from xllm.python.models.kimi_k3_text import KimiK3ForCausalLM

            # C++ publishes flat runtime/topology fields. Keep checkpoint-only
            # nested configuration within this model's config-only factory.
            model_path = config.get("model_path")
            if model_path is not None:
                with (Path(model_path) / "config.json").open() as source:
                    config = {**json.load(source), **config}
            language_model = KimiK3ForCausalLM(config)
        self.vision_model = KimiK3VisionModel(config)
        self.language_model = language_model

    @property
    def supports_prefix_cache(self) -> bool:
        return self.language_model.supports_prefix_cache

    @property
    def model(self) -> torch.nn.Module:
        return self.language_model.model

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        return self.language_model.compute_logits(hidden, selected_idxes)

    def encode(self, pixel_values: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        """Return full encoder rows in media order for executor chunk slicing."""
        outputs = self.vision_model(pixel_values, grid_thws)
        if not outputs:
            reference = next(self.vision_model.parameters())
            return reference.new_empty((0, self.vision_model.config.text_hidden_size))
        return torch.cat(outputs, dim=0)

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
        *,
        image_mask: torch.Tensor | None = None,
        video_mask: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        hidden = self.language_model.get_input_embeddings(input_ids)
        for rows, mask in ((image_embeds, image_mask), (video_embeds, video_mask)):
            if rows is None:
                continue
            if mask is None or mask.dtype != torch.bool or mask.numel() != hidden.shape[0]:
                raise ValueError("Expected one scheduled visual mask entry per token")
            if rows.ndim != 2 or rows.shape[1] != hidden.shape[1]:
                raise ValueError("Invalid visual embedding width")
            hidden.masked_scatter_(mask.reshape(-1, 1), rows.to(hidden))
        return MultimodalEmbeddings(hidden)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.language_model(input_ids, positions, input_embedding)

    def load_weights(self, state_dicts: list[Any]) -> set[str]:
        tp_rank, tp_size = self.tp_rank, self.tp_size
        loaded = self.vision_model.load_weights(state_dicts, tp_rank, tp_size)
        loaded.update(self.language_model.load_weights(state_dicts, tp_rank, tp_size))
        return loaded


__all__ = ["KimiK3ForConditionalGeneration"]

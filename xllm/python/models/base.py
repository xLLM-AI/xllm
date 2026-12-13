# Copyright 2025-2026 The xLLM Authors.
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

"""Shared base for Python model-executor causal LMs.

A concrete model builds its own graph, lm_head, and config; the wiring that is
identical across models -- the weight-loading entry point and logits
computation -- lives here.

Model forward is driven by the runners owned by Python ModelExecutor;
PyCausalLM no longer calls model.forward() directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from xllm.python.model_loader import StateDictLike


def pick_config_value(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = config.get(key)
        if value is not None:
            return value
    return default


def vision_grid_dimensions(grid_thw: torch.Tensor | list[list[int]]) -> list[list[int]]:
    if isinstance(grid_thw, torch.Tensor):
        dimensions = cast("list[list[int]]", grid_thw.tolist())  # pyright: ignore[reportUnknownMemberType]
        return [[int(t), int(h), int(w)] for t, h, w in dimensions]
    return grid_thw


def vision_spatial_position_ids(
    patch_height: int, patch_width: int, merge_size: int, device: torch.device
) -> torch.Tensor:
    vertical = torch.arange(patch_height, device=device).unsqueeze(1).expand(-1, patch_width)
    horizontal = torch.arange(patch_width, device=device).unsqueeze(0).expand(patch_height, -1)
    ids = torch.stack((vertical, horizontal), dim=-1)
    merged_shape = (patch_height // merge_size, merge_size, patch_width // merge_size, merge_size, 2)
    return ids.reshape(merged_shape).transpose(1, 2).reshape(-1, 2)


@dataclass(frozen=True)
class MultimodalEmbeddings:
    """Per-step decoder inputs owned by the caller across request preparation.

    DeepStack models supply a tuple, including an empty tuple for text-only
    chunks. Other models leave it unset so decoder graph admission is preserved.
    """

    input_embedding: torch.Tensor
    deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None


def merge_visual_embeddings(
    input_ids: torch.Tensor,
    embed_tokens: nn.Module,
    hidden_size: int,
    modalities: Sequence[tuple[torch.Tensor | None, int]],
) -> MultimodalEmbeddings:
    """Match per-chunk features to distinct image and video placeholder IDs."""
    visual_rows = []
    for embeds, token_id in modalities:
        if embeds is None:
            continue
        indices = (input_ids == token_id).nonzero().flatten()
        expected_shape = (indices.numel(), hidden_size)
        if tuple(embeds.shape) != expected_shape:
            raise ValueError(f"visual embedding shape {tuple(embeds.shape)} does not match {expected_shape}")
        if expected_shape[0] == 0:
            continue
        visual_rows.append((embeds, indices))

    inputs_embeds = embed_tokens(input_ids)
    for embeds, indices in visual_rows:
        # Copy whole token rows; elementwise masked_scatter uses AI CPU on Ascend.
        inputs_embeds.index_copy_(0, indices, embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype))
    return MultimodalEmbeddings(inputs_embeds)


class PyModelBase(nn.Module):
    """Base class for causal LMs the C++ ``PyCausalLM`` bridge drives.

    Subclass contract:
      * build ``self.model`` and ``self.lm_head``;
      * implement ``load_weights()``.
    """

    model: nn.Module
    lm_head: nn.Module | None
    hidden_rotation: torch.Tensor | None = None
    _lm_head_rotation: torch.Tensor | None = None

    @staticmethod
    def resolve_dtype(config: Mapping[str, object]) -> torch.dtype:
        dtype = config.get("dtype") or config.get("torch_dtype") or torch.bfloat16
        if isinstance(dtype, torch.dtype):
            return dtype
        resolved = getattr(torch, str(dtype), None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"Unknown dtype: {dtype!r}")
        return resolved

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = hidden.index_select(0, selected_idxes)
        head = cast("nn.Module", self.lm_head)
        rotation = self._lm_head_rotation
        if rotation is None:
            return cast("torch.Tensor", head(hidden))
        head_dtype = cast("torch.Tensor", head.weight).dtype
        rotated = (hidden.to(rotation.dtype) @ rotation).to(head_dtype)
        logits = cast("torch.Tensor", head(rotated))
        return logits.to(hidden.dtype)

    # -- weight loading -------------------------------------------------------
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        """Load checkpoint weights into this model's parameters.

        Called by the C++ bridge (``PyCausalLM::load_model``).
        The model owns ALL weight transform logic: TP slicing, fused-weight
        concatenation, format conversion, etc.
        """
        raise NotImplementedError

    def rotate_context_projection(self, target: PyModelBase) -> None:
        rotation = target.hidden_rotation
        if rotation is None:
            return
        projection = cast("torch.Tensor | None", getattr(self.model, "context_projection_weight", None))
        if projection is not None:
            with torch.no_grad():
                blocks = projection.float().reshape(-1, rotation.size(0))
                frame = rotation.to(device=projection.device, dtype=torch.float32)
                projection.copy_((blocks @ frame).reshape_as(projection))

    def share_lm_head(self, target: PyModelBase) -> None:
        if self.lm_head is None:
            self.lm_head = target.lm_head
            rotation = target.hidden_rotation
            if rotation is not None and getattr(self.model, "context_projection_weight", None) is not None:
                self._lm_head_rotation = rotation

    def share_embed_tokens(self, target: PyModelBase) -> None:
        if cast("nn.Module | None", self.model.embed_tokens) is None:
            self.model.embed_tokens = target.model.embed_tokens
            rotation = target.hidden_rotation
            if rotation is not None and getattr(self.model, "context_projection_weight", None) is not None:
                self.model.embedding_rotation = rotation

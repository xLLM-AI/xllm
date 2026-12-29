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

import torch
from torch import nn

from xllm_omni.python.dit.models.transformers.wan_i2v import (
    WanI2VBlock,
    WanSparseAttention,
    _ConditionSlot,
    _ProjectedCondition,
)


class WanI2VCacheBlock(nn.Module):
    def __init__(self, block: WanI2VBlock, index: int) -> None:
        super().__init__()
        self.block = block
        self._index = index

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        timestep_proj: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        live_rows: int,
        rainfusion: WanSparseAttention | None = None,
        shared_first_block: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        stage_conditions: dict[tuple[str, int], _ProjectedCondition] | None = None,
        branch: str = "positive",
    ) -> torch.Tensor:
        slot = _ConditionSlot(stage_conditions, branch, self._index) if stage_conditions is not None else None
        if self._index == 0 and shared_first_block is not None:
            # CFG's first self-attention is shared and has already run once.
            states, modulation = shared_first_block
            return self.block.finish(states, encoder_hidden_states, modulation, slot)
        self.block.set_self_attention(live_rows, rainfusion)
        if slot is None:
            return self.block(hidden_states, encoder_hidden_states, timestep_proj, rotary)
        return self.block(hidden_states, encoder_hidden_states, timestep_proj, rotary, condition_slot=slot)


class WanI2VCacheStack(nn.Module):
    def __init__(self, blocks: nn.ModuleList) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(WanI2VCacheBlock(block, index) for index, block in enumerate(blocks))

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states, encoder_hidden_states, **kwargs)
        return hidden_states

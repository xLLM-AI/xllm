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
from diffusers.models.transformers.transformer_wan import WanTransformerBlock
from torch import nn

from xllm.python.dit.models.transformers.wan_i2v import _finish_first_block


class WanI2VCacheBlock(nn.Module):
    def __init__(self, block: WanTransformerBlock, first: bool) -> None:
        super().__init__()
        self.block = block
        self._first = first

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        timestep_proj: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        live_rows: int,
        shared_first_block: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        self.block.attn1.processor.live_rows = live_rows
        if self._first and shared_first_block is not None:
            # CFG's first self-attention is shared and has already run once.
            states, modulation = shared_first_block
            return _finish_first_block(self.block, states, encoder_hidden_states, modulation)
        return self.block(hidden_states, encoder_hidden_states, timestep_proj, rotary)


class WanI2VCacheStack(nn.Module):
    def __init__(self, blocks: nn.ModuleList) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(WanI2VCacheBlock(block, first=index == 0) for index, block in enumerate(blocks))

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states, encoder_hidden_states, **kwargs)
        return hidden_states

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

from typing import TYPE_CHECKING

import torch
from torch import nn

from xllm.python.dit.models.transformers.minimax_h3 import _forward_block, _LaserAttention
from xllm.python.dit.parallel import SequenceParallel

if TYPE_CHECKING:
    from xllm_kernel.ops.attention.rainfusion.backend import MinimaxH3RainfusionRequest


class MiniMaxH3CacheBlock(nn.Module):
    def __init__(self, block: nn.Module, sp: SequenceParallel, laser: _LaserAttention | None, layer_index: int) -> None:
        super().__init__()
        self.block = block
        self._sp = sp
        self._laser = laser
        self._layer_index = layer_index

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        temb: torch.Tensor,
        modulation_indices: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        live_rows: int,
        fuse_block: bool = False,
        rainfusion: "MinimaxH3RainfusionRequest | None" = None,
    ) -> torch.Tensor:
        return _forward_block(
            self.block,
            hidden_states,
            temb=temb,
            modulation_indices=modulation_indices,
            rotary=rotary,
            live_rows=live_rows,
            sp=self._sp,
            laser=self._laser,
            fuse_block=fuse_block,
            rainfusion=rainfusion,
            layer_index=self._layer_index,
        )


class MiniMaxH3CacheStack(nn.Module):
    def __init__(self, blocks: nn.ModuleList, sp: SequenceParallel, laser: _LaserAttention | None) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(MiniMaxH3CacheBlock(block, sp, laser, index) for index, block in enumerate(blocks))

    def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states, **kwargs)
        return hidden_states

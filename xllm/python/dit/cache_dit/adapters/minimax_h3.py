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

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import nn

from xllm.python.dit.models.transformers.minimax_h3 import AdaLNStep, _forward_block, _LaserAttention, batch_block_adaln
from xllm.python.dit.parallel import SequenceParallel, TensorParallel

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
        get_adaln: Callable[[int], tuple[torch.Tensor, ...]] | None = None,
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
            adaln_params=get_adaln(self._layer_index) if get_adaln is not None else None,
            rainfusion=rainfusion,
            layer_index=self._layer_index,
        )


class MiniMaxH3CacheStack(nn.Module):
    def __init__(self, blocks: nn.ModuleList, sp: SequenceParallel, laser: _LaserAttention | None) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(MiniMaxH3CacheBlock(block, sp, laser, index) for index, block in enumerate(blocks))
        self._tp: TensorParallel | None = None
        self._groups: dict[int, tuple[tuple[int, ...], tuple[nn.Module, ...]]] = {}
        self._layers = tuple(blocks)

    def configure_adaln(self, tp: TensorParallel, fn: int, bn: int) -> None:
        # Cache-DiT always runs both ends and either runs or skips the entire middle.
        self._tp = tp
        end = len(self._layers) - bn
        outer = (*range(fn), *range(end, len(self._layers)))
        self._groups = {0: (outer, self._layers[:fn] + self._layers[end:])}
        if fn < end:
            self._groups[fn] = (tuple(range(fn, end)), self._layers[fn:end])

    def forward(
        self, hidden_states: torch.Tensor, *, temb: torch.Tensor, adaln_step: AdaLNStep | None = None, **kwargs: object
    ) -> torch.Tensor:
        tp = self._tp
        if tp is not None and tp.size > 1:
            # A Cache-DiT hit never requests layer Fn. Populate that group only on a full step.
            params = adaln_step if adaln_step is not None else {}

            def get_adaln(index: int) -> tuple[torch.Tensor, ...]:
                if index not in params and index in self._groups:
                    indices, layers = self._groups[index]
                    params.update(zip(indices, batch_block_adaln(layers, temb, tp), strict=True))
                return params[index]

            kwargs["get_adaln"] = get_adaln
        for block in self.blocks:
            hidden_states = block(hidden_states, temb=temb, **kwargs)
        return hidden_states

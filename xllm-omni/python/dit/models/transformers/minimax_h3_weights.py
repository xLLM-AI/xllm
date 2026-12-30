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

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from xllm_omni.python.dit.parallel import ParallelLinear, TensorParallel


class MiniMaxH3Projection(NamedTuple):
    path: str
    row: bool = False
    packed: bool = False


MINIMAX_H3_BLOCK_PROJECTIONS = (
    MiniMaxH3Projection("attn.to_q"),
    MiniMaxH3Projection("attn.to_k"),
    MiniMaxH3Projection("attn.to_v"),
    MiniMaxH3Projection("attn.to_out.0", row=True),
    MiniMaxH3Projection("ff.net.0.proj", packed=True),
    MiniMaxH3Projection("ff.net.2", row=True),
)

MINIMAX_H3_VSA_PROJECTIONS = (*MINIMAX_H3_BLOCK_PROJECTIONS, MiniMaxH3Projection("attn.to_gate_compress"))


class PDDParallelLinear(ParallelLinear):
    """Shard channels within each fine-grid head, then fuse only the current block."""

    def __init__(self, base: nn.Linear, tp: TensorParallel, steps: int) -> None:
        super().__init__(nn.Linear(base.in_features, base.out_features * steps, device="meta"), tp)
        self._steps = steps

    def shard(self, value: torch.Tensor, parameter: str) -> torch.Tensor:
        heads = value.unflatten(0, (self._steps, -1))
        return heads.chunk(self._group.size, dim=1)[self._group.rank].flatten(0, 1)

    def forward(self, hidden_states: torch.Tensor, start: int, weights: torch.Tensor) -> torch.Tensor:
        def fuse(parameter: torch.Tensor) -> torch.Tensor:
            heads = parameter.unflatten(0, (self._steps, -1)).narrow(0, start, weights.numel())
            return torch.einsum("n,n...->...", weights, heads)

        return F.linear(hidden_states, fuse(self.weight), fuse(self.bias))


def minimax_h3_w8a8_weight_names(num_layers: int) -> frozenset[str]:
    return frozenset(
        f"transformer_blocks.{index}.{projection.path}.weight"
        for index in range(num_layers)
        for projection in MINIMAX_H3_BLOCK_PROJECTIONS
    )

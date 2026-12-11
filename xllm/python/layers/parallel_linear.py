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

"""Tensor-parallel linear projections with caller-supplied collectives."""

from collections.abc import Callable
from typing import Protocol

import torch
from torch import nn
from torch.nn import functional as F


class _TensorParallelGroup(Protocol):
    @property
    def rank(self) -> int: ...

    @property
    def size(self) -> int: ...

    def reduce(self, tensor: torch.Tensor, /) -> torch.Tensor: ...

    def gather(self, tensor: torch.Tensor, /) -> torch.Tensor: ...


class ParallelLinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        group: _TensorParallelGroup,
        *,
        row: bool = False,
        gather: bool = False,
        packed: bool = False,
        row_matmul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None,
    ) -> None:
        super().__init__()
        self._group = group
        self._row = row
        self._gather = gather
        self._packed = packed
        self._row_matmul = row_matmul
        axis = 1 if row else 0
        parts = 2 if packed else 1
        shape = list(base.weight.shape)
        if shape[axis] % (group.size * parts):
            raise ValueError(f"Cannot shard linear weight {shape} across {group.size} ranks")
        shape[axis] //= group.size
        self.weight = nn.Parameter(torch.empty(shape, device="meta"), requires_grad=False)
        bias_size = base.out_features if row else shape[0]
        bias = nn.Parameter(torch.empty(bias_size, device="meta"), requires_grad=False)
        self.register_parameter("bias", bias if base.bias is not None else None)

    def shard(self, value: torch.Tensor, parameter: str) -> torch.Tensor:
        if self._row:
            return value if parameter == "bias" else value.chunk(self._group.size, dim=1)[self._group.rank]
        if self._packed:
            # The converted SwiGLU projection stores up and gate contiguously.
            return torch.cat([part.chunk(self._group.size)[self._group.rank] for part in value.chunk(2)])
        return value.chunk(self._group.size)[self._group.rank]

    def prepare_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Prepare a validated local shard on its execution device."""
        return weight

    def _project_local(self, hidden_states: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return F.linear(hidden_states, self.weight, bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._row:
            result = self._row_matmul(hidden_states, self.weight) if self._row_matmul is not None else None
            if result is None:
                result = self._group.reduce(self._project_local(hidden_states, None))
            return result if self.bias is None else result + self.bias
        result = self._project_local(hidden_states, self.bias)
        return self._group.gather(result) if self._gather else result

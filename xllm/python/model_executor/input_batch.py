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

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class InputBatch:
    """Native token payload and real-request offsets, with optional graph padding."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    num_tokens: int
    query_start_loc: tuple[int, ...]
    is_prefilling: tuple[bool, ...]
    is_padding: torch.Tensor | None

    @property
    def num_tokens_after_padding(self) -> int:
        return self.input_ids.shape[0]

    @classmethod
    def from_runtime(
        cls,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefilling: Sequence[int],
        q_cu_seq_lens: Sequence[int],
    ) -> InputBatch:
        if input_ids.dim() != 1:
            raise ValueError("InputBatch input_ids must be one-dimensional")
        num_tokens = input_ids.shape[0]
        if positions.dim() not in (1, 2) or positions.shape[-1] != num_tokens:
            raise ValueError("positions do not match input_ids")

        prefill_flags = tuple(map(bool, is_prefilling))
        num_reqs = len(prefill_flags)
        q_cu_seq_lens = tuple(q_cu_seq_lens[: num_reqs + 1])
        if len(q_cu_seq_lens) != num_reqs + 1 or q_cu_seq_lens[0] != 0:
            raise ValueError("q_cu_seq_lens must delimit every request and start at zero")
        if q_cu_seq_lens[-1] > num_tokens:
            raise ValueError("request layout exceeds input token count")
        return cls(input_ids, positions, num_tokens, q_cu_seq_lens, prefill_flags, is_padding=None)

    def bind_graph_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_padding: torch.Tensor,
    ) -> InputBatch:
        """Bind this batch to a graph bucket's persistent input addresses."""
        token_capacity = input_ids.shape[0]
        if token_capacity < self.num_tokens:
            raise ValueError("graph token capacity is smaller than the actual token count")
        if positions.dim() not in (1, 2) or positions.shape[-1] != token_capacity:
            raise ValueError("graph positions do not match the token capacity")
        if is_padding.shape != (token_capacity,):
            raise ValueError("graph padding mask does not match the token capacity")
        if is_padding.dtype != torch.bool:
            raise TypeError("graph padding mask must use bool")
        if is_padding.device != input_ids.device:
            raise ValueError("graph padding mask must be on the input device")

        return replace(self, input_ids=input_ids, positions=positions, is_padding=is_padding)

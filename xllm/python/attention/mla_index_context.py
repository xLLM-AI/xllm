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
#

"""Typed algorithm-specific contexts for the generic MLA index contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from xllm.python.attention.backend import MlaIndexContext


def is_compact_kpool_tail(tail: torch.Tensor | None) -> bool:
    """The compressed-tail layout contract: bf16 ``[slots, 2, capacity, dim]``."""
    return tail is not None and tail.ndim == 4 and tail.dtype == torch.bfloat16


@dataclass(frozen=True, slots=True)
class KPoolIndexContext:
    """KPool state owned by an MLA indexer with compressed index tails."""

    tail: torch.Tensor
    tail_read_indices: torch.Tensor | None
    tail_write_indices: torch.Tensor | None
    triton_compatible: bool = False


class MlaIndexContextBuilder(Protocol):
    @staticmethod
    def build(
        common: MlaIndexContext,
        index_history_limit: int,
        tail: torch.Tensor | None,
        io_indices: tuple[torch.Tensor | None, torch.Tensor | None],
        triton_compatible: bool,
    ) -> MlaIndexContext: ...


@dataclass(frozen=True, kw_only=True)
class KPoolMlaIndexContext(MlaIndexContext):
    index_history_limit: int
    kpool: KPoolIndexContext | None = None

    @staticmethod
    def build(
        common: MlaIndexContext,
        index_history_limit: int,
        tail: torch.Tensor | None,
        io_indices: tuple[torch.Tensor | None, torch.Tensor | None],
        triton_compatible: bool,
    ) -> KPoolMlaIndexContext:
        kpool = KPoolIndexContext(tail, *io_indices, triton_compatible) if tail is not None else None
        return KPoolMlaIndexContext(**vars(common), index_history_limit=index_history_limit, kpool=kpool)

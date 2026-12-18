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

"""CUDA sparse-attention kernels.

None of these have a CUDA kernel yet. The signatures are the contract a CUDA
implementation has to meet; see ``kernels_npu/sparse_attention.py`` for the
reference behaviour.
"""

from __future__ import annotations

import torch


def lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    selected_count: int,
) -> torch.Tensor:
    raise NotImplementedError("lightning_indexer has no CUDA kernel")


def quant_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_dequant_scale: torch.Tensor,
    key_dequant_scale: torch.Tensor,
    metadata: torch.Tensor,
    q_cu_seq_lens: torch.Tensor | None,
    kv_seq_lens: torch.Tensor | None,
    block_table: torch.Tensor | None,
    selected_count: int,
    cmp_ratio: int = 1,
) -> torch.Tensor:
    raise NotImplementedError(
        "quant_lightning_indexer has no CUDA kernel; sparse attention on CUDA is not supported yet"
    )


def quant_lightning_indexer_metadata(
    query: torch.Tensor,
    key: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sparse_count: int,
) -> torch.Tensor:
    raise NotImplementedError(
        "quant_lightning_indexer_metadata has no CUDA kernel; sparse attention on CUDA is not supported yet"
    )


def scatter_nd_update(
    value: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor,
) -> None:
    raise NotImplementedError("scatter_nd_update has no CUDA kernel; sparse attention on CUDA is not supported yet")


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    q_cu_seq_lens: torch.Tensor | None,
    kv_seq_lens: torch.Tensor | None,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    scale_value: float,
    *,
    return_softmax_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    raise NotImplementedError("sparse attention on CUDA is not supported yet")


__all__ = [
    "lightning_indexer",
    "quant_lightning_indexer",
    "quant_lightning_indexer_metadata",
    "scatter_nd_update",
    "sparse_flash_attention",
]

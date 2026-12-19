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

"""NPU sparse-attention kernels."""

from __future__ import annotations

import torch
from xllm_kernel.ops.attention import dsa as _dsa_attention
from xllm_kernel.ops.attention.dsa.indexer import lightning_indexer_out as _lightning_indexer_out
from xllm_kernel.ops.attention.dsa.indexer import pool_key_indexer as _pool_key_indexer
from xllm_kernel.ops.attention.dsa.indexer import (
    quant_lightning_indexer as quant_lightning_indexer,
)
from xllm_kernel.ops.attention.dsa.indexer import (
    quant_lightning_indexer_metadata as _quant_lightning_indexer_metadata,
)
from xllm_kernel.ops.attention.dsa.indexer import (
    scatter_nd_update as scatter_nd_update,
)


def supports_pool_key_indexer(head_dim: int, topk: int, pool_size: int) -> bool:
    return head_dim == 128 and 1 <= pool_size <= 128 and 1 <= topk <= 8192 and topk % pool_size == 0


def pool_key_indexer(
    query: torch.Tensor,
    pool_key: torch.Tensor,
    weights: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk: int,
    pool_size: int,
) -> torch.Tensor:
    if pool_key.ndim != 4 or pool_key.shape[2:] != (1, 128) or pool_key.numel() == 0:
        raise ValueError("pool_key must have shape [block_num, block_size, 1, 128]")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("pool indexer requires float16 or bfloat16 queries")
    if block_table.ndim != 2:
        raise ValueError("pool indexer requires a two-dimensional block table")
    if any(t.device != query.device for t in (pool_key, weights, kv_seq_lens, block_table)):
        raise ValueError("all inputs must be on the same NPU device")
    indices, _ = _pool_key_indexer(
        query,
        pool_key,
        (weights * (query.size(2) ** -0.5)).to(query.dtype),
        torch.remainder(kv_seq_lens, pool_size),
        actual_seq_k=torch.div(kv_seq_lens, pool_size, rounding_mode="floor"),
        block_table=block_table.to(dtype=torch.int32).contiguous(),
        layout_k="PA_BBND",
        topk=topk,
        pool_size=pool_size,
    )
    return indices.reshape(*query.shape[:2], -1)


def quant_lightning_indexer_metadata(
    query: torch.Tensor,
    key: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sparse_count: int,
) -> torch.Tensor:
    return _quant_lightning_indexer_metadata(
        query.size(-2),
        key.size(2),
        query.size(-1),
        q_cu_seq_lens,
        kv_seq_lens,
        max_seqlen_q,
        max_seqlen_k,
        sparse_count,
        1,
    )


def lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    selected_count: int,
) -> torch.Tensor:
    shape = (query.size(0), key.size(2) if key.ndim >= 3 else 1, selected_count)
    return _lightning_indexer_out(
        query,
        key,
        weights,
        q_cu_seq_lens[1:],
        kv_seq_lens,
        block_table,
        "TND",
        "PA_BSND",
        selected_count,
        3,
        9223372036854775807,
        9223372036854775807,
        False,
        torch.empty(shape, dtype=torch.int32, device=query.device),
        torch.empty(shape, dtype=torch.bfloat16, device=query.device),
    )


def sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    scale_value: float,
    *,
    return_softmax_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if (query_rope is None) != (key_rope is None):
        raise ValueError("query_rope and key_rope must both be present or absent")
    sparse_mode = 0 if return_softmax_lse else 3
    if query_rope is not None:
        output, maximum, total = _dsa_attention.sparse_flash_attention_lse(
            query,
            key,
            key,
            sparse_indices,
            block_table,
            q_cu_seq_lens[1:],
            kv_seq_lens,
            query_rope,
            key_rope,
            scale_value,
            1,
            "TND",
            "PA_BSND",
            sparse_mode,
            return_softmax_lse=return_softmax_lse,
        )
    else:
        output, maximum, total = torch.ops.npu.npu_sparse_flash_attention(
            query,
            key,
            key,
            sparse_indices,
            scale_value,
            block_table=block_table,
            actual_seq_lengths_query=q_cu_seq_lens[1:],
            actual_seq_lengths_kv=kv_seq_lens,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=sparse_mode,
            attention_mode=2,
            return_softmax_lse=return_softmax_lse,
        )
    return output, maximum + torch.log(total) if return_softmax_lse else None


def write_mla_c8_kv_cache(
    slot_mapping: torch.Tensor,
    key_latent: torch.Tensor,
    key_rope: torch.Tensor,
    packed_cache: torch.Tensor,
) -> None:
    """Pack rows as int8 NoPE, bf16 RoPE, and fp32 scales."""
    if key_rope.dtype != torch.bfloat16:
        msg = f"SFA C8 packed rope path expects bf16 rope, got dtype={key_rope.dtype}."
        raise RuntimeError(msg)
    num_tokens = key_latent.size(0)
    kv_lora = key_latent.size(-1)
    rope_dim = key_rope.size(-1)
    cache_head_dim = packed_cache.size(-1)
    expected = kv_lora + 2 * rope_dim + 4 * (kv_lora // 128)
    if cache_head_dim != expected:
        msg = f"SFA C8 packed cache has {cache_head_dim} bytes/row, expected {expected}."
        raise RuntimeError(msg)
    nope, scales = torch.ops.npu.npu_dynamic_block_quant(
        key_latent.contiguous().view(-1, 1, kv_lora),
        dst_type=torch.int8,
        row_block_size=1,
        col_block_size=128,
    )
    packed = torch.cat(
        (
            nope.reshape(num_tokens, kv_lora),
            key_rope.reshape(num_tokens, rope_dim).view(torch.int8),
            scales.reshape(num_tokens, -1).view(torch.int8),
        ),
        dim=-1,
    )
    scatter_nd_update(
        packed_cache.view(-1, cache_head_dim),
        slot_mapping.reshape(-1, 1).to(torch.int32),
        packed,
    )


def kv_quant_sparse_flash_attention(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    packed_cache: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor | None,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    scale_value: float,
) -> torch.Tensor:
    """Attend to packed C8 KV rows with embedded RoPE values and scales."""
    return torch.ops.npu.npu_kv_quant_sparse_flash_attention(
        torch.cat((query, query_rope), dim=-1),
        packed_cache,
        packed_cache,
        sparse_indices,
        scale_value,
        2,
        2,
        block_table=block_table,
        actual_seq_lengths_query=q_cu_seq_lens[1:],
        actual_seq_lengths_kv=kv_seq_lens,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=query_rope.size(-1),
    )


__all__ = [
    "write_mla_c8_kv_cache",
    "kv_quant_sparse_flash_attention",
    "lightning_indexer",
    "pool_key_indexer",
    "supports_pool_key_indexer",
    "quant_lightning_indexer",
    "quant_lightning_indexer_metadata",
    "scatter_nd_update",
    "sparse_flash_attention",
]


def quantize_indexer_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The A3 indexer rounds its per-head scale to FP16 before quantizing Q.
    query_fp32 = query.float()
    scale = (query_fp32.abs().amax(dim=-1) / 127).half().clamp_min(2.0**-24)
    codes = (query_fp32 / scale.float().unsqueeze(-1)).round().clamp(-127, 127)
    return codes.to(torch.int8), scale

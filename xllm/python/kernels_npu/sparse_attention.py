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

from sys import maxsize as INT64_MAX

import torch
from xllm_kernel.ops.attention import dsa as _dsa_attention
from xllm_kernel.ops.attention.dsa.indexer import lightning_indexer
from xllm_kernel.ops.attention.dsa.indexer import pool_key_indexer as _pool_key_indexer
from xllm_kernel.ops.attention.dsa.indexer import (
    quant_lightning_indexer as quant_lightning_indexer,
)
from xllm_kernel.ops.attention.dsa.indexer import (
    quant_lightning_indexer_metadata as quant_lightning_indexer_metadata,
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
    pool_tail_k: torch.Tensor,
    topk: int,
    pool_size: int,
    *,
    actual_seq_q: torch.Tensor | None = None,
    actual_seq_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    if query.ndim not in (3, 4) or query.numel() == 0:
        raise ValueError("query must be a nonempty rank-3 or rank-4 tensor")
    if not supports_pool_key_indexer(query.size(-1), topk, pool_size):
        raise ValueError("PoolKeyIndexer requires head_dim=128, 1 <= pool_size <= 128, and a divisible topk <= 8192")
    packed_key = block_table is None and pool_key.ndim == 3
    if query.ndim == 4:
        batch_size = query.size(0)
        expected_weights_shape = query.shape[:3]
        if actual_seq_q is not None:
            raise ValueError("actual_seq_q is only valid for TND")
    else:
        if actual_seq_q is None:
            raise ValueError("packed queries require actual_seq_q")
        if actual_seq_q.dtype != torch.int32 or actual_seq_q.dim() != 1:
            raise TypeError("actual_seq_q must be a rank-1 int32 tensor")
        batch_size = pool_tail_k.numel()
        expected_weights_shape = query.shape[:2]

    if block_table is not None:
        if pool_key.dim() != 4 or pool_key.size(2) != 1 or pool_key.size(-1) != 128 or pool_key.numel() == 0:
            raise ValueError("pool_key must have shape [block_num, block_size, 1, 128]")
        if (
            actual_seq_k is None
            or actual_seq_k.dtype != torch.int32
            or actual_seq_k.dim() != 1
            or block_table.dtype != torch.int32
            or block_table.dim() != 2
            or actual_seq_k.numel() != batch_size
            or block_table.size(0) != batch_size
        ):
            raise ValueError("PA_BBND requires per-batch int32 actual_seq_k and block_table")
    elif packed_key:
        if pool_key.size(1) != 1 or pool_key.size(-1) != 128 or pool_key.numel() == 0:
            raise ValueError("pool_key must have shape [T2, 1, 128]")
        if actual_seq_k is None:
            raise ValueError("packed keys require actual_seq_k")
        if actual_seq_k.dtype != torch.int32 or actual_seq_k.dim() != 1:
            raise TypeError("actual_seq_k must be a rank-1 int32 tensor")
    else:
        if (
            pool_key.dim() != 4
            or pool_key.size(0) != batch_size
            or pool_key.size(2) != 1
            or pool_key.size(-1) != 128
            or pool_key.numel() == 0
        ):
            raise ValueError("pool_key must have shape [B, S2, 1, 128]")
        if actual_seq_k is not None:
            raise ValueError("batched dense keys do not use actual_seq_k")
    if weights.shape != expected_weights_shape:
        raise ValueError("weights shape must match query layout")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("query must be float16 or bfloat16")
    if pool_key.dtype != query.dtype or weights.dtype != query.dtype:
        raise TypeError("query, pool_key, and weights must have the same dtype")
    if pool_tail_k.dtype != torch.int32 or pool_tail_k.dim() != 1:
        raise TypeError("pool_tail_k must be a rank-1 int32 tensor")
    inputs = (
        pool_key,
        weights,
        pool_tail_k,
        actual_seq_q,
        actual_seq_k,
        block_table,
    )
    if query.device.type != "npu" or any(tensor.device != query.device for tensor in inputs if tensor is not None):
        raise ValueError("all inputs must be on the same NPU device")
    if pool_tail_k.numel() != batch_size:
        raise ValueError("pool_tail_k must have one element per batch")
    if actual_seq_q is not None and actual_seq_q.numel() not in (
        batch_size,
        batch_size + 1,
    ):
        raise ValueError("actual_seq_q must contain one length per batch")
    if actual_seq_k is not None and actual_seq_k.numel() not in (
        batch_size,
        batch_size + 1,
    ):
        raise ValueError("actual_seq_k must contain one length per batch")
    if actual_seq_q is not None and actual_seq_q.numel() == batch_size + 1:
        actual_seq_q = actual_seq_q[1:]
    if actual_seq_k is not None and actual_seq_k.numel() == batch_size + 1:
        actual_seq_k = actual_seq_k[1:]
    if actual_seq_q is not None:
        actual_seq_q = actual_seq_q.contiguous()
    if actual_seq_k is not None:
        actual_seq_k = actual_seq_k.contiguous()
    if block_table is not None:
        block_table = block_table.contiguous()
    return _pool_key_indexer(
        query,
        pool_key,
        weights,
        pool_tail_k,
        actual_seq_q=actual_seq_q,
        actual_seq_k=actual_seq_k,
        block_table=block_table,
        topk=topk,
        pool_size=pool_size,
    )[0]


def sparse_flash_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor | None,
    actual_seq_lengths_query: torch.Tensor | None,
    actual_seq_lengths_kv: torch.Tensor | None,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    scale_value: float,
) -> torch.Tensor:
    npu_out, _, _ = sparse_flash_attention_lse(
        q,
        kv,
        sparse_indices,
        scale_value=scale_value,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope,
        key_rope=key_rope,
    )
    return npu_out


def sparse_flash_attention_lse(
    q: torch.Tensor,
    kv: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor | None,
    actual_seq_lengths_query: torch.Tensor | None,
    actual_seq_lengths_kv: torch.Tensor | None,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    scale_value: float,
    *,
    is_causal: bool = True,
    return_softmax_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attend to selected blocks and optionally return softmax max/sum for LSE merge.

    Select the interface before execution. The custom RoPE operator has a
    distinct ACLNN symbol; the same-name legacy SFA symbol has a shorter ABI
    than the native CANN interface and can shadow it in custom OPP installs.
    NoPE models keep the native interface because the custom LSE kernel
    requires RoPE tensors.
    """
    if (query_rope is None) != (key_rope is None):
        raise ValueError("query_rope and key_rope must both be present or absent")
    if query_rope is not None:
        return _dsa_attention.sparse_flash_attention_lse(
            q,
            kv,
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
            query_rope,
            key_rope,
            scale_value,
            is_causal=is_causal,
            return_softmax_lse=return_softmax_lse,
        )
    output, softmax_max, softmax_sum = torch.ops.npu.npu_sparse_flash_attention(
        q,
        kv,
        kv,
        sparse_indices,
        scale_value,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3 if is_causal else 0,
        pre_tokens=INT64_MAX,
        next_tokens=INT64_MAX,
        attention_mode=2,
        return_softmax_lse=return_softmax_lse,
    )
    return output, softmax_max, softmax_sum


def dynamic_block_quant(
    x: torch.Tensor,
    dst_type: torch.dtype = torch.int8,
    row_block_size: int = 1,
    col_block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int8 values and one fp32 scale per quantization tile."""
    return torch.ops.npu.npu_dynamic_block_quant(
        x,
        dst_type=dst_type,
        row_block_size=row_block_size,
        col_block_size=col_block_size,
    )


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
    nope, scales = dynamic_block_quant(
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
    actual_seq_lengths_query: torch.Tensor | None,
    actual_seq_lengths_kv: torch.Tensor | None,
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
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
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
    "dynamic_block_quant",
    "write_mla_c8_kv_cache",
    "kv_quant_sparse_flash_attention",
    "lightning_indexer",
    "pool_key_indexer",
    "supports_pool_key_indexer",
    "quant_lightning_indexer",
    "quant_lightning_indexer_metadata",
    "scatter_nd_update",
    "sparse_flash_attention",
    "sparse_flash_attention_lse",
]

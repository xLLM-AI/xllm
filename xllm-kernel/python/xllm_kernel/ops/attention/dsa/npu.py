# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
from __future__ import annotations

import torch

from xllm_kernel.ops.attention.dsa import SPARSE_FLASH_ATTENTION_LSE
from xllm_kernel.ops.attention.dsa.indexer import scatter_nd_update
from xllm_kernel.ops.attention.dsv41 import v41_index_query_quant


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
    attention = (
        SPARSE_FLASH_ATTENTION_LSE.get_prepared().function
        if query_rope is not None
        else torch.ops.npu.npu_sparse_flash_attention
    )
    output, maximum, total = attention(
        query,
        key,
        key,
        sparse_indices,
        scale_value=scale_value,
        block_table=block_table,
        actual_seq_lengths_query=q_cu_seq_lens[1:],
        actual_seq_lengths_kv=kv_seq_lens,
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0 if return_softmax_lse else 3,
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
        raise RuntimeError(f"SFA C8 packed rope path expects bf16 rope, got dtype={key_rope.dtype}.")
    rows, width = key_latent.shape[0], key_latent.shape[-1]
    expected = width + 2 * key_rope.size(-1) + 4 * (width // 128)
    if packed_cache.size(-1) != expected:
        raise RuntimeError(f"SFA C8 packed cache has {packed_cache.size(-1)} bytes/row, expected {expected}.")
    nope, scales = torch.ops.npu.npu_dynamic_block_quant(
        key_latent.contiguous().view(-1, 1, width),
        dst_type=torch.int8,
        row_block_size=1,
        col_block_size=128,
    )
    rope_bytes = key_rope.reshape(rows, key_rope.size(-1)).view(torch.int8)
    scale_bytes = scales.reshape(rows, -1).view(torch.int8)
    packed = torch.cat((nope.reshape(rows, width), rope_bytes, scale_bytes), dim=-1)
    scatter_nd_update(packed_cache.view(-1, expected), slot_mapping.reshape(-1, 1).int(), packed)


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
    output: torch.Tensor = torch.ops.npu.npu_kv_quant_sparse_flash_attention(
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
    return output


def supports_pool_key_indexer(query: torch.Tensor, topk: int, pool_size: int) -> bool:
    return query.size(-1) == 128 and 1 <= pool_size <= 128 and 1 <= topk <= 8192 and topk % pool_size == 0


def quantize_indexer_query(query: torch.Tensor, *, graph_mode: bool) -> tuple[torch.Tensor, torch.Tensor]:
    limit = 4096
    if query.dtype == torch.bfloat16 and query.is_contiguous() and query.size(0):
        if query.size(0) <= limit:
            return v41_index_query_quant(query)
        if not graph_mode:
            codes, scales = zip(*map(v41_index_query_quant, torch.split(query, limit)), strict=True)
            return torch.cat(codes), torch.cat(scales)
    return quantize_indexer_query_torch(query)


def quantize_indexer_query_torch(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The A3 indexer rounds its per-head scale to FP16 before quantizing Q.
    query_fp32 = query.float()
    scale = (query_fp32.abs().amax(dim=-1) / 127).half().clamp_min(2.0**-24)
    codes = (query_fp32 / scale.float().unsqueeze(-1)).round().clamp(-127, 127)
    return codes.to(torch.int8), scale


def paged_sparse_flash_attention_v2(
    query: torch.Tensor,
    key: torch.Tensor,
    selection: torch.Tensor,
    table: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return paged sparse attention and the softmax statistics for merging banks."""
    return torch.ops.xllm_kernel.paged_sparse_flash_attention_v2(
        query, key, selection, table, q_cu_seq_lens, kv_seq_lens, query_rope, key_rope, scale
    )


__all__ = [
    "kv_quant_sparse_flash_attention",
    "sparse_flash_attention",
    "supports_pool_key_indexer",
    "write_mla_c8_kv_cache",
]

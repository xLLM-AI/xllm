# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""DeepSeek V4 KV compression and shared KV attention."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsv4.ascendc",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.ascendc.{name}",),
            ),
        ),
    )
    for name, mutates in (
        ("compressor", ("kv_state", "score_state")),
        ("sparse_attn_sharedkv", ()),
        ("sparse_attn_sharedkv_metadata", ()),
    )
)
_COMPRESSOR, _SPARSE_ATTN_SHAREDKV, _SPARSE_ATTN_SHAREDKV_METADATA = OPERATIONS


def compressor(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    kv_block_table: torch.Tensor | None,
    score_block_table: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    seqused: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    rope_head_dim: int,
    cmp_ratio: int,
    coff: int,
    norm_eps: float,
    rotary_mode: int,
    enable_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool KV along the token axis by ``cmp_ratio`` (NSA-style compressor).

    ``kv_state`` and ``score_state`` are updated in place.

    Returns ``(cmp_kv, wkv_proj, softmax_res, norm_x, norm_rstd)``. The attention
    path consumes ``cmp_kv``.
    """
    # Match the C++ compressor's metadata placement before dispatch.
    kv_block_table = kv_block_table.to(x.device) if kv_block_table is not None else None
    score_block_table = score_block_table.to(x.device) if score_block_table is not None else None
    cu_seqlens = cu_seqlens.to(x.device) if cu_seqlens is not None else None
    seqused = seqused.to(x.device) if seqused is not None else None
    start_pos = start_pos.to(x.device) if start_pos is not None else None
    return _COMPRESSOR.get_prepared().function(
        x,
        wkv,
        wgate,
        kv_state,
        score_state,
        ape,
        norm_weight,
        rope_sin,
        rope_cos,
        kv_block_table,
        score_block_table,
        cu_seqlens,
        seqused,
        start_pos,
        rope_head_dim,
        cmp_ratio,
        coff,
        norm_eps,
        rotary_mode,
        enable_grad,
    )


def sparse_attn_sharedkv(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_block_table: torch.Tensor,
    seqused_kv: torch.Tensor,
    metadata: torch.Tensor,
    sliding_window: int,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cmp_kv: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None,
    cmp_sparse_indices: torch.Tensor | None = None,
    cmp_ratio: int = 1,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    return _SPARSE_ATTN_SHAREDKV.get_prepared().function(
        q,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        seqused_kv,
        sinks,
        metadata,
        cmp_ratio,
        sliding_window,
    )


def sparse_window_attention(
    query: torch.Tensor,
    kv_parts: tuple[torch.Tensor, ...],
    cached_tokens: torch.Tensor,
    compressed_indices: torch.Tensor | None,
    sinks: torch.Tensor | None,
    *,
    out: torch.Tensor,
) -> None:
    import torch

    scale = query.shape[-1] ** -0.5
    num_queries = query.shape[0]
    sliding_window = kv_parts[0].shape[0]
    key_positions = cached_tokens + torch.arange(-sliding_window, num_queries, device=query.device)
    positions = key_positions[sliding_window:, None]
    visible = (key_positions >= (positions - sliding_window + 1).clamp_min(0)) & (key_positions <= positions)
    kv = torch.cat(kv_parts, dim=0).to(torch.float32)
    if compressed_indices is not None:
        picks = compressed_indices.to(torch.int64)
        num_rows = kv.shape[0]
        offset = visible.shape[-1]
        valid = (picks >= 0) & (picks < num_rows - offset)
        visible = torch.nn.functional.pad(visible, (0, num_rows + 1 - offset))
        visible.scatter_(1, torch.where(valid, picks + offset, num_rows), True)
        visible = visible[:, :num_rows]

    for start in range(0, num_queries, 256):
        query_slice = slice(start, start + 256)
        scores = torch.einsum("shd,nd->shn", query[query_slice].to(torch.float32), kv) * scale
        scores.masked_fill_(~visible[query_slice].unsqueeze(1), float("-inf"))
        row_max = scores.amax(dim=-1).clamp_min(-1e30)
        probs = torch.exp(scores - row_max.unsqueeze(-1))
        denominator = probs.sum(dim=-1)
        if sinks is not None:
            denominator = denominator + torch.exp(sinks - row_max)
        values = torch.einsum("shn,nd->shd", probs, kv)
        out[query_slice] = values / denominator.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)


def sparse_attn_sharedkv_metadata(
    num_heads_q: int,
    seqused_kv: torch.Tensor,
    sliding_window: int,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cmp_ratio: int = 1,
    cmp_topk: int = 0,
) -> torch.Tensor:
    return _SPARSE_ATTN_SHAREDKV_METADATA.get_prepared().function(
        num_heads_q,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        seqused_kv,
        sliding_window,
        cmp_ratio,
        cmp_topk,
    )

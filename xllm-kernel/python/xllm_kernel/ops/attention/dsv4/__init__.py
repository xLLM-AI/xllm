# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""DeepSeek V4 KV compression and shared KV attention."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

ASCENDC_OPERATIONS = tuple(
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
_COMPRESSOR, _SPARSE_ATTN_SHAREDKV, _SPARSE_ATTN_SHAREDKV_METADATA = ASCENDC_OPERATIONS

SWA_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, (), False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsv4.aclnn",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.aclnn.{name}",),
            ),
        ),
    )
    for name in ("sparse_flash_mla_swa_metadata", "sparse_flash_mla_swa")
)
_SWA_METADATA, _SWA = SWA_OPERATIONS
OPERATIONS = (*ASCENDC_OPERATIONS, *SWA_OPERATIONS)

__all__ = [
    *(op.contract.operation for op in OPERATIONS),
    "supports_sparse_flash_mla_swa",
]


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
    state_table: torch.Tensor | None,
    q_cu_seq_lens: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor:
    ratio = ape.size(0)
    if state_table is not None:
        state_table = state_table.to(x.device)
    compressed: torch.Tensor
    compressed, _, _, _, _ = _COMPRESSOR.get_prepared().function(
        x,
        wkv,
        wgate,
        kv_state,
        score_state,
        ape,
        norm_weight,
        rope_sin,
        rope_cos,
        state_table,
        state_table,
        q_cu_seq_lens.to(x.device).contiguous() if q_cu_seq_lens is not None else None,
        None,
        start_pos.to(x.device) if start_pos is not None else None,
        rope_cos.size(-1),
        ratio,
        2 if ratio == 4 else 1,
        norm_eps,
        2,
        False,
    )
    return compressed


def cp_kv_offsets(kv: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
    return kv.new_tensor(list(accumulate(lengths, initial=0)))


def sparse_attn_sharedkv(
    q: torch.Tensor,
    ori_kv: torch.Tensor | None,
    cmp_kv: torch.Tensor | None,
    cmp_sparse_indices: torch.Tensor | None,
    ori_block_table: torch.Tensor | None,
    cmp_block_table: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_ori_kv: torch.Tensor | None,
    seqused_kv: torch.Tensor,
    sinks: torch.Tensor | None,
    metadata: torch.Tensor | None,
    cmp_ratio: int,
    sliding_window: int,
) -> torch.Tensor:
    """Two-stage sparse attention over original and compressed KV."""
    output: torch.Tensor
    output, _ = _SPARSE_ATTN_SHAREDKV.get_prepared().function(
        q,
        ori_kv,
        cmp_kv,
        None,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        None,
        None,
        seqused_kv,
        sinks,
        metadata,
        q.size(-1) ** -0.5,
        cmp_ratio,
        4,
        3,
        sliding_window - 1,
        0,
        "TND" if cu_seqlens_q is not None else "BSND",
        "PA_ND",
        False,
    )
    return output


def sparse_attn_sharedkv_metadata(
    num_heads_q: int,
    cache: torch.Tensor,
    empty: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_ori_kv: torch.Tensor | None,
    seqused_kv: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    cmp_topk: int,
    cmp_ratio: int,
    sliding_window: int,
) -> torch.Tensor:
    """Build the AICPU tiling metadata for :func:`sparse_attn_sharedkv`."""
    return _SPARSE_ATTN_SHAREDKV_METADATA.get_prepared().function(
        num_heads_q,
        1,
        cache.size(-1),
        cu_seqlens_q,
        cu_seqlens_ori_kv if cu_seqlens_ori_kv is not None else empty,
        empty,
        empty,
        seqused_kv,
        max(seqused_kv.numel(), 1),
        max_seqlen_q,
        max_seqlen_kv,
        0,
        cmp_topk,
        cmp_ratio,
        4,
        3,
        sliding_window - 1,
        0,
        "TND" if cu_seqlens_q is not None else "BSND",
        "PA_ND",
        True,
        cmp_ratio > 1,
    )


def supports_sparse_flash_mla_swa() -> bool:
    """Check the SoC and the installed sparse MLA operator ABI."""
    import torch

    from xllm_kernel import _npu_binding  # noqa: F401

    return torch.ops.xllm_kernel.supports_sparse_flash_mla_swa()


def sparse_flash_mla_swa_metadata(
    cu_seqlens_q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    ori_block_table: torch.Tensor,
    max_kv_len: int,
    num_heads: int,
    page_size: int,
    max_swa_kv_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return SWA indices, per-request lengths and the ACLNN tiling metadata."""
    return _SWA_METADATA.get_prepared().function(
        cu_seqlens_q, kv_seq_lens, ori_block_table, max_kv_len, num_heads, page_size, max_swa_kv_len
    )


def sparse_flash_mla_swa(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    ori_sparse_indices: torch.Tensor,
    ori_topk_length: torch.Tensor,
    sinks: torch.Tensor | None,
    metadata: torch.Tensor,
) -> torch.Tensor:
    """Run sliding-window MLA decode on the original paged KV cache."""
    return _SWA.get_prepared().function(
        q, ori_kv, ori_block_table, cu_seqlens_q, kv_seq_lens, ori_sparse_indices, ori_topk_length, sinks, metadata
    )

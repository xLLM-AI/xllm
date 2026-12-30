# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""MLA preprocessing, sparse attention and execution metadata APIs."""

from __future__ import annotations

from functools import cache
from itertools import pairwise
from types import ModuleType
from typing import TYPE_CHECKING, Optional

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

    from xllm_kernel.ops.attention.dsv41.indexer import CompressedAttentionMetadata

MLA_PREPROCESS_V2_CONTRACT = OpContract(
    "mla_preprocess_v2", 1, ("kv_cache", "rope_cache"), False, "fused_quantized_mla"
)
MLA_PREPROCESS_V2_OPERATION = Operation(
    MLA_PREPROCESS_V2_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.attention.mla.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.mla_preprocess_v2",),
        ),
    ),
)

CANN_BINDINGS = (
    ("sparse_flash_mla", "sparse_flash_mla", ()),
    ("sparse_flash_mla_metadata", "sparse_flash_mla_metadata", ()),
    ("mla_prolog_v3", "mla_prolog", ("kv_cache", "kr_cache")),
)
CANN_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.mla.ops_transformer",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "cann_ops_transformer"),
                implementations=(f"npu.ops_transformer.{name}",),
            ),
        ),
    )
    for name, _, mutates in CANN_BINDINGS
)
_CANN_OPERATIONS = {operation.contract.operation: operation for operation in CANN_OPERATIONS}

OPERATIONS = (MLA_PREPROCESS_V2_OPERATION, *CANN_OPERATIONS)

__all__ = [
    *(op.contract.operation for op in OPERATIONS),
    "has_mla_preprocess_v2",
]


def public_modules() -> tuple[ModuleType, ...]:
    from xllm_kernel.ops.attention.mla import torch
    from xllm_kernel.ops.attention.mla.npu import weights

    return (torch, weights)


def has_prepared_sparse_flash_mla() -> bool:
    return all(
        _CANN_OPERATIONS[name].prepared is not None for name in ("sparse_flash_mla", "sparse_flash_mla_metadata")
    )


@cache
def has_mla_preprocess_v2() -> bool:
    """Return whether the installed device package exports the fused ACLNN API."""
    import torch

    from xllm_kernel import _ascendc_opp  # noqa: F401

    return bool(torch.ops.xllm_kernel.has_mla_preprocess_v2())


def mla_preprocess_v2(
    hidden: torch.Tensor,
    input_norm_weight: torch.Tensor,
    input_norm_bias: torch.Tensor,
    qkv_input_scale: torch.Tensor,
    qkv_input_offset: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_deq_scale: torch.Tensor,
    qkv_quant_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    q_norm_bias: torch.Tensor,
    q_b_input_scale: torch.Tensor,
    q_b_input_offset: torch.Tensor,
    q_b_weight: torch.Tensor,
    q_b_deq_scale: torch.Tensor,
    q_b_quant_bias: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    w_uk: torch.Tensor,
    kv_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_lora_rank: int,
    qk_rope_head_dim: int,
    norm_epsilon: float,
    cache_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Q-down, Q-latent and Q-RoPE and update the selected KV cache slots.

    The weights use the MLAPO v2 packed layouts. The cache mode selects ND or
    FRACTAL_NZ storage. The caller owns both caches throughout graph replay.
    """
    return MLA_PREPROCESS_V2_OPERATION.get_prepared().function(
        hidden,
        input_norm_weight,
        input_norm_bias,
        qkv_input_scale,
        qkv_input_offset,
        qkv_weight,
        qkv_deq_scale,
        qkv_quant_bias,
        q_norm_weight,
        q_norm_bias,
        q_b_input_scale,
        q_b_input_offset,
        q_b_weight,
        q_b_deq_scale,
        q_b_quant_bias,
        kv_norm_weight,
        rope_cos,
        rope_sin,
        w_uk,
        kv_cache,
        rope_cache,
        slot_mapping,
        q_lora_rank,
        qk_rope_head_dim,
        norm_epsilon,
        cache_mode,
    )


def sparse_flash_mla(
    q: torch.Tensor,
    ori_kv: torch.Tensor | None = None,
    cmp_kv: torch.Tensor | None = None,
    ori_sparse_indices: torch.Tensor | None = None,
    cmp_sparse_indices: torch.Tensor | None = None,
    ori_block_table: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_ori_kv: torch.Tensor | None = None,
    cu_seqlens_cmp_kv: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_ori_kv: torch.Tensor | None = None,
    seqused_cmp_kv: torch.Tensor | None = None,
    cmp_residual_kv: torch.Tensor | None = None,
    ori_topk_length: torch.Tensor | None = None,
    cmp_topk_length: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    metadata: torch.Tensor | None = None,
    softmax_scale: float = 1.0,
    cmp_ratio: int = 1,
    ori_mask_mode: int = 0,
    cmp_mask_mode: int = 0,
    ori_win_left: int = -1,
    ori_win_right: int = -1,
    layout_q: str = "BSND",
    layout_kv: str = "BSND",
    topk_value_mode: int = 1,
    return_softmax_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend over original and compressed KV, optionally returning softmax LSE."""
    return (
        _CANN_OPERATIONS["sparse_flash_mla"]
        .get_prepared()
        .function(
            q,
            ori_kv=ori_kv,
            cmp_kv=cmp_kv,
            ori_sparse_indices=ori_sparse_indices,
            cmp_sparse_indices=cmp_sparse_indices,
            ori_block_table=ori_block_table,
            cmp_block_table=cmp_block_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            seqused_q=seqused_q,
            seqused_ori_kv=seqused_ori_kv,
            seqused_cmp_kv=seqused_cmp_kv,
            cmp_residual_kv=cmp_residual_kv,
            ori_topk_length=ori_topk_length,
            cmp_topk_length=cmp_topk_length,
            sinks=sinks,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=cmp_ratio,
            ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q=layout_q,
            layout_kv=layout_kv,
            topk_value_mode=topk_value_mode,
            return_softmax_lse=return_softmax_lse,
        )
    )


def sparse_flash_mla_metadata(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_ori_kv: Optional[torch.Tensor] = None,
    seqused_cmp_kv: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None,
    ori_topk_length: Optional[torch.Tensor] = None,
    cmp_topk_length: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_ori_kv: Optional[int] = None,
    max_seqlen_cmp_kv: Optional[int] = None,
    ori_topk: Optional[int] = None,
    cmp_topk: Optional[int] = None,
    cmp_ratio: Optional[int] = None,
    ori_mask_mode: Optional[int] = None,
    cmp_mask_mode: Optional[int] = None,
    ori_win_left: Optional[int] = None,
    ori_win_right: Optional[int] = None,
    layout_q: Optional[str] = None,
    layout_kv: Optional[str] = None,
    has_ori_kv: Optional[bool] = None,
    has_cmp_kv: Optional[bool] = None,
) -> torch.Tensor:
    """Build device tiling metadata for original and compressed KV attention."""
    return (
        _CANN_OPERATIONS["sparse_flash_mla_metadata"]
        .get_prepared()
        .function(
            num_heads_q,
            num_heads_kv,
            head_dim,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            seqused_q=seqused_q,
            seqused_ori_kv=seqused_ori_kv,
            seqused_cmp_kv=seqused_cmp_kv,
            cmp_residual_kv=cmp_residual_kv,
            ori_topk_length=ori_topk_length,
            cmp_topk_length=cmp_topk_length,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_ori_kv=max_seqlen_ori_kv,
            max_seqlen_cmp_kv=max_seqlen_cmp_kv,
            ori_topk=ori_topk,
            cmp_topk=cmp_topk,
            cmp_ratio=cmp_ratio,
            ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q=layout_q,
            layout_kv=layout_kv,
            has_ori_kv=has_ori_kv,
            has_cmp_kv=has_cmp_kv,
        )
    )


def _sparse_swa_mask(sliding_window: int, sparse_original: bool, cmp_ratio: int) -> tuple[int, int, int]:
    # Explicit original KV indices already encode the sliding-window bounds.
    return (0 if sparse_original else 4, 3 if cmp_ratio else 0, sliding_window - 1)


def sparse_swa_mla_metadata(
    query: tuple[torch.Tensor, int] | CompressedAttentionMetadata,
    seqused_kv: torch.Tensor,
    cache: torch.Tensor,
    num_heads_q: int,
    max_seqlen_kv: int,
    sliding_window: int,
    *,
    max_seqlen_cmp_kv: int = 0,
    ori_topk_length: torch.Tensor | None = None,
    ori_sparse_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(query, tuple):
        cu_seqlens_q, max_seqlen_q = query
        cmp_ratio = cmp_topk = 0
        seqused_cmp_kv = cmp_residual_kv = None
    else:
        cu_seqlens_q = query.offsets
        cu_q = query.host_offsets
        max_seqlen_q = cu_q.step if isinstance(cu_q, range) else max((b - a for a, b in pairwise(cu_q)), default=0)
        cmp_ratio, cmp_topk = query.ratio, query.topk
        seqused_cmp_kv, cmp_residual_kv = query.committed, query.residual
    ori_topk = ori_sparse_indices.size(-1) if ori_sparse_indices is not None else 0
    ori_mask_mode, cmp_mask_mode, ori_win_left = _sparse_swa_mask(sliding_window, bool(ori_topk), cmp_ratio)
    return sparse_flash_mla_metadata(
        num_heads_q,
        1,
        cache.size(-1),
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=seqused_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        cmp_residual_kv=cmp_residual_kv,
        ori_topk_length=ori_topk_length,
        batch_size=seqused_kv.numel(),
        max_seqlen_q=max_seqlen_q,
        max_seqlen_ori_kv=max_seqlen_kv,
        max_seqlen_cmp_kv=max_seqlen_cmp_kv,
        ori_topk=ori_topk,
        cmp_topk=cmp_topk,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=bool(cmp_ratio),
    )


def sparse_swa_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    block_table: torch.Tensor,
    seqused_kv: torch.Tensor,
    sinks: torch.Tensor | None,
    metadata: tuple[torch.Tensor, torch.Tensor] | CompressedAttentionMetadata,
    sliding_window: int,
    *,
    cmp_kv: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None,
    cmp_indices: torch.Tensor | None = None,
    ori_sparse_indices: torch.Tensor | None = None,
    ori_topk_length: torch.Tensor | None = None,
) -> torch.Tensor:
    if sinks is None:
        import torch

        # CANN A3 requires a sink tensor. -inf contributes no softmax mass.
        sinks = torch.full((q.size(1),), -float("inf"), dtype=torch.float32, device=q.device)
    tiling: torch.Tensor | None
    if isinstance(metadata, tuple):
        cu_seqlens_q, tiling = metadata
        cmp_ratio, committed, residual = 0, None, None
    else:
        cu_seqlens_q, tiling = metadata.offsets, metadata.mla_tiling
        cmp_ratio, committed, residual = metadata.ratio, metadata.committed, metadata.residual
    ori_mask_mode, cmp_mask_mode, ori_win_left = _sparse_swa_mask(
        sliding_window, ori_sparse_indices is not None, cmp_ratio
    )
    output, _ = sparse_flash_mla(
        q,
        ori_kv=kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_indices,
        ori_block_table=block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=seqused_kv,
        seqused_cmp_kv=committed,
        cmp_residual_kv=residual,
        ori_topk_length=ori_topk_length,
        sinks=sinks,
        metadata=tiling,
        softmax_scale=q.size(-1) ** -0.5,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=ori_win_left,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    return output


def mla_prolog_v3(
    token_x: torch.Tensor,
    weight_dq: torch.Tensor,
    weight_uq_qr: torch.Tensor,
    weight_uk: torch.Tensor,
    weight_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    kv_cache: torch.Tensor,
    kr_cache: torch.Tensor,
    *,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    cache_index: Optional[torch.Tensor] = None,
    dequant_scale_x: Optional[torch.Tensor] = None,
    dequant_scale_w_dq: Optional[torch.Tensor] = None,
    dequant_scale_w_uq_qr: Optional[torch.Tensor] = None,
    dequant_scale_w_dkv_kr: Optional[torch.Tensor] = None,
    quant_scale_ckv: Optional[torch.Tensor] = None,
    quant_scale_ckr: Optional[torch.Tensor] = None,
    smooth_scales_cq: Optional[torch.Tensor] = None,
    actual_seq_len: Optional[torch.Tensor] = None,
    k_nope_clip_alpha: Optional[torch.Tensor] = None,
    rmsnorm_epsilon_cq: float = 1e-05,
    rmsnorm_epsilon_ckv: float = 1e-05,
    cache_mode: str = "PA_BSND",
    query_norm_flag: bool = False,
    weight_quant_mode: int = 0,
    kv_cache_quant_mode: int = 0,
    query_quant_mode: int = 0,
    ckvkr_repo_mode: int = 0,
    quant_scale_repo_mode: int = 0,
    tile_size: int = 128,
    qc_qr_scale: float = 1.0,
    kc_scale: float = 1.0,
    token_x_dtype: Optional[int] = None,
    weight_dq_dtype: Optional[int] = None,
    weight_uq_qr_dtype: Optional[int] = None,
    weight_dkv_kr_dtype: Optional[int] = None,
    kv_cache_dtype: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project MLA query and key components, updating KV and rotary caches."""
    return (
        _CANN_OPERATIONS["mla_prolog_v3"]
        .get_prepared()
        .function(
            token_x,
            weight_dq,
            weight_uq_qr,
            weight_uk,
            weight_dkv_kr,
            rmsnorm_gamma_cq,
            rmsnorm_gamma_ckv,
            kv_cache,
            kr_cache,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            cache_index=cache_index,
            dequant_scale_x=dequant_scale_x,
            dequant_scale_w_dq=dequant_scale_w_dq,
            dequant_scale_w_uq_qr=dequant_scale_w_uq_qr,
            dequant_scale_w_dkv_kr=dequant_scale_w_dkv_kr,
            quant_scale_ckv=quant_scale_ckv,
            quant_scale_ckr=quant_scale_ckr,
            smooth_scales_cq=smooth_scales_cq,
            actual_seq_len=actual_seq_len,
            k_nope_clip_alpha=k_nope_clip_alpha,
            rmsnorm_epsilon_cq=rmsnorm_epsilon_cq,
            rmsnorm_epsilon_ckv=rmsnorm_epsilon_ckv,
            cache_mode=cache_mode,
            query_norm_flag=query_norm_flag,
            weight_quant_mode=weight_quant_mode,
            kv_cache_quant_mode=kv_cache_quant_mode,
            query_quant_mode=query_quant_mode,
            ckvkr_repo_mode=ckvkr_repo_mode,
            quant_scale_repo_mode=quant_scale_repo_mode,
            tile_size=tile_size,
            qc_qr_scale=qc_qr_scale,
            kc_scale=kc_scale,
            token_x_dtype=token_x_dtype,
            weight_dq_dtype=weight_dq_dtype,
            weight_uq_qr_dtype=weight_uq_qr_dtype,
            weight_dkv_kr_dtype=weight_dkv_kr_dtype,
            kv_cache_dtype=kv_cache_dtype,
        )
    )

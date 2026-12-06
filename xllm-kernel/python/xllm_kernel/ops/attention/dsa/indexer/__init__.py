# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Key pooling, sparse indexing, metadata generation and cache updates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

ASCENDC_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsa.indexer.ascendc",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.ascendc.{name}",),
            ),
        ),
    )
    for name, mutates in (
        ("quant_lightning_indexer", ()),
        ("quant_lightning_indexer_metadata", ()),
        ("scatter_nd_update", ("value",)),
    )
)
_INDEXER, _METADATA, _SCATTER = ASCENDC_OPERATIONS

LIGHTNING_INDEXER_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, bool(mutates), "lightning_indexer"),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsa.indexer.npu",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.aclnn.{name}",),
            ),
        ),
    )
    for name, mutates in (
        ("lightning_indexer", ()),
        ("lightning_indexer_out", ("sparse_indices_out", "sparse_values_out")),
    )
)
_LIGHTNING_INDEXER, _LIGHTNING_INDEXER_OUT = LIGHTNING_INDEXER_OPERATIONS

CANN_BINDINGS = (
    ("key_pool", "key_pool", ("state_cache",)),
    ("pool_key_indexer", "pool_key_indexer", ()),
    ("quant_lightning_indexer_v2", "quant_lightning_indexer", ()),
    ("quant_lightning_indexer_v2_metadata", "quant_lightning_indexer_metadata", ()),
)
CANN_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsa.indexer.cann",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "cann_ops_transformer"),
                implementations=(f"npu.ops_transformer.{name}",),
            ),
        ),
    )
    for name, _, mutates in CANN_BINDINGS
)
_CANN_OPERATIONS = {operation.contract.operation: operation for operation in CANN_OPERATIONS}
OPERATIONS = (*ASCENDC_OPERATIONS, *LIGHTNING_INDEXER_OPERATIONS, *CANN_OPERATIONS)


def has_cann_indexer_operators() -> bool:
    """Return whether the installed cann_ops_transformer exports this family's operators."""
    from xllm_kernel.ops.attention.dsa.indexer._cann_exports import MISSING_OPERATORS

    return not MISSING_OPERATORS


def quant_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_dequant_scale: torch.Tensor,
    key_dequant_scale: torch.Tensor,
    metadata: torch.Tensor,
    query_seq_lengths: torch.Tensor | None,
    key_seq_lengths: torch.Tensor | None,
    block_table: torch.Tensor | None,
    selected_count: int,
    cmp_ratio: int = 1,
) -> torch.Tensor:
    """Return int32 top-k token offsets for packed queries and a paged quantized key cache."""
    return _INDEXER.get_prepared().function(
        query,
        key,
        weights,
        query_dequant_scale,
        key_dequant_scale,
        metadata,
        query_seq_lengths,
        key_seq_lengths,
        block_table,
        selected_count,
        cmp_ratio,
    )


def quant_lightning_indexer_metadata(
    num_heads_q: int,
    num_heads_k: int,
    head_dim: int,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sparse_count: int,
    cmp_ratio: int,
) -> torch.Tensor:
    """Produce the device metadata consumed by the packed quantized indexer."""
    return _METADATA.get_prepared().function(
        num_heads_q,
        num_heads_k,
        head_dim,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        max_seqlen_q,
        max_seqlen_k,
        sparse_count,
        cmp_ratio,
    )


def scatter_nd_update(value: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor) -> None:
    """Update cache rows in place with int32 or int64 indices, skipping negative padding indices."""
    _SCATTER.get_prepared().function(value, indices, updates)


def lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_seq_lengths: torch.Tensor | None,
    key_seq_lengths: torch.Tensor | None,
    block_table: torch.Tensor | None,
    layout_query: str,
    layout_key: str,
    selected_count: int,
    sparse_mode: int,
    pre_tokens: int,
    next_tokens: int,
    return_value: bool,
) -> torch.Tensor:
    """Select the key blocks each query attends to.

    Args:
        query: Query tensor laid out as ``layout_query``.
        key: Key cache laid out as ``layout_key``.
        weights: Per-head indexer weights.
        query_seq_lengths: Query length of every sequence, or ``None``.
        key_seq_lengths: Key length of every sequence, or ``None``.
        block_table: Paged key-cache block table, or ``None``.
        layout_query: Query layout, ``"TND"`` or ``"BSND"``.
        layout_key: Key layout, for example ``"PA_BSND"``.
        selected_count: Key blocks kept per query.
        sparse_mode: Sparse masking mode.
        pre_tokens: Tokens visible before the query position.
        next_tokens: Tokens visible after the query position.
        return_value: Whether CANN also computes the indexer scores.

    Returns:
        Selected key indices of dtype ``torch.int32``.
    """
    return _LIGHTNING_INDEXER.get_prepared().function(
        query,
        key,
        weights,
        query_seq_lengths,
        key_seq_lengths,
        block_table,
        layout_query,
        layout_key,
        selected_count,
        sparse_mode,
        pre_tokens,
        next_tokens,
        return_value,
    )


def lightning_indexer_out(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_seq_lengths: torch.Tensor | None,
    key_seq_lengths: torch.Tensor | None,
    block_table: torch.Tensor | None,
    layout_query: str,
    layout_key: str,
    selected_count: int,
    sparse_mode: int,
    pre_tokens: int,
    next_tokens: int,
    return_value: bool,
    sparse_indices_out: torch.Tensor,
    sparse_values_out: torch.Tensor,
) -> torch.Tensor:
    """Select key blocks and write the results to caller-owned buffers."""
    return _LIGHTNING_INDEXER_OUT.get_prepared().function(
        query,
        key,
        weights,
        query_seq_lengths,
        key_seq_lengths,
        block_table,
        layout_query,
        layout_key,
        selected_count,
        sparse_mode,
        pre_tokens,
        next_tokens,
        return_value,
        sparse_indices_out,
        sparse_values_out,
    )


def key_pool(
    hidden_states: torch.Tensor,
    wk: torch.Tensor,
    gate_weight: torch.Tensor,
    ape: torch.Tensor,
    state_cache: torch.Tensor,
    cache_block_table: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_bias: Optional[torch.Tensor] = None,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    cmp_ratio: int = 4,
    norm_eps: float = 1e-06,
    rotary_mode: int = 1,
) -> torch.Tensor:
    """Project and pool keys, caching incomplete compression groups in place."""
    return (
        _CANN_OPERATIONS["key_pool"]
        .get_prepared()
        .function(
            hidden_states,
            wk,
            gate_weight,
            ape,
            state_cache,
            cache_block_table,
            start_pos,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            cos=cos,
            sin=sin,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            cmp_ratio=cmp_ratio,
            norm_eps=norm_eps,
            rotary_mode=rotary_mode,
        )
    )


def pool_key_indexer(
    query: torch.Tensor,
    pool_key: torch.Tensor,
    weights: torch.Tensor,
    pool_tail_k: torch.Tensor,
    *,
    actual_seq_q: torch.Tensor | None = None,
    actual_seq_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    layout_q: str = "BSND",
    layout_k: str = "BSND",
    topk: int = 2048,
    pool_size: int = 16,
    mask_mode: int = 3,
    quant_mode: int = -1,
    return_value: bool = False,
    sparse_indices_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank pooled keys and expand selected pools to token indices."""
    return (
        _CANN_OPERATIONS["pool_key_indexer"]
        .get_prepared()
        .function(
            query,
            pool_key,
            weights,
            pool_tail_k,
            actual_seq_q=actual_seq_q,
            actual_seq_k=actual_seq_k,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            layout_q=layout_q,
            layout_k=layout_k,
            topk=topk,
            pool_size=pool_size,
            mask_mode=mask_mode,
            quant_mode=quant_mode,
            return_value=return_value,
            sparse_indices_mode=sparse_indices_mode,
        )
    )


def quant_lightning_indexer_v2(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_dequant_scale: torch.Tensor,
    key_dequant_scale: torch.Tensor,
    topk: int,
    quant_mode: int,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
    metadata: torch.Tensor | None = None,
    max_seqlen_q: int = -1,
    layout_q: str = "BSND",
    layout_k: str = "BSND",
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    return_value: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank quantized keys using the V2 indexer ABI and optional tiling metadata."""
    return (
        _CANN_OPERATIONS["quant_lightning_indexer_v2"]
        .get_prepared()
        .function(
            query,
            key,
            weights,
            query_dequant_scale,
            key_dequant_scale,
            topk,
            quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            block_table=block_table,
            output_idx_offset=output_idx_offset,
            metadata=metadata,
            max_seqlen_q=max_seqlen_q,
            layout_q=layout_q,
            layout_k=layout_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            return_value=return_value,
        )
    )


def quant_lightning_indexer_v2_metadata(
    num_heads_q: int,
    num_heads_k: int,
    head_dim: int,
    topk: int,
    quant_mode: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    cmp_residual_k: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    layout_q: Optional[str] = None,
    layout_k: Optional[str] = None,
    mask_mode: Optional[int] = None,
    cmp_ratio: Optional[int] = None,
) -> torch.Tensor:
    """Build device tiling metadata for V2 quantized indexing."""
    return (
        _CANN_OPERATIONS["quant_lightning_indexer_v2_metadata"]
        .get_prepared()
        .function(
            num_heads_q,
            num_heads_k,
            head_dim,
            topk,
            quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            layout_q=layout_q,
            layout_k=layout_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
        )
    )

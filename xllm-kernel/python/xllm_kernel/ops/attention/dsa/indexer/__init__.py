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
        OpContract(name, version, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsa.indexer.ascendc",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.ascendc.{name}",),
            ),
        ),
    )
    for name, version, mutates in (
        ("quant_lightning_indexer", 1, ()),
        ("quant_lightning_indexer_metadata", 2, ()),
        ("scatter_nd_update", 1, ("value",)),
    )
)
_INDEXER, _METADATA, _SCATTER = ASCENDC_OPERATIONS

LIGHTNING_INDEXER = Operation(
    OpContract("lightning_indexer", 2, (), aliases_inputs=False, numerical_mode="lightning_indexer"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.dsa.indexer.npu",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.aclnn.lightning_indexer",),
        ),
    ),
)

CANN_BINDINGS = (
    ("key_pool", "key_pool", ("state_cache",)),
    ("pool_key_indexer", "pool_key_indexer", ()),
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
OPERATIONS = (*ASCENDC_OPERATIONS, LIGHTNING_INDEXER, *CANN_OPERATIONS)


def rotate_hadamard(input: torch.Tensor, hadamard: torch.Tensor) -> torch.Tensor:
    return input.matmul(hadamard).mul_(input.size(-1) ** -0.5)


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
    query_seq_lengths: torch.Tensor,
    key_seq_lengths: torch.Tensor,
    block_table: torch.Tensor,
    *,
    topk: int,
) -> torch.Tensor:
    """Select key blocks for each query."""
    return LIGHTNING_INDEXER.get_prepared().function(
        query, key, weights, query_seq_lengths, key_seq_lengths, block_table, topk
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
    topk: int = 2048,
    pool_size: int = 16,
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
            layout_q="TND" if query.ndim == 3 else "BSND",
            layout_k="PA_BBND" if block_table is not None else "TND" if pool_key.ndim == 3 else "BSND",
            topk=topk,
            pool_size=pool_size,
            mask_mode=3,
            quant_mode=quant_mode,
            return_value=return_value,
            **({"sparse_indices_mode": sparse_indices_mode} if sparse_indices_mode else {}),
        )
    )

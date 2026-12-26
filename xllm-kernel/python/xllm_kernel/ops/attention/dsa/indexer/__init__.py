# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Key pooling, sparse indexing, metadata generation and cache updates."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
    for name, mutates in (("lightning_indexer", ()),)
)
(_LIGHTNING_INDEXER,) = LIGHTNING_INDEXER_OPERATIONS

CANN_BINDINGS = (("pool_key_indexer", "pool_key_indexer", ()),)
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
(_POOL_KEY_INDEXER,) = CANN_OPERATIONS
KPOOL = Operation(
    OpContract("update_compact_kpool_fast", 1, ("compressed_cache", "tail_cache"), False, "fp32_softmax_pool"),
    (
        BackendModule(
            module="xllm_kernel.ops.attention.dsa.indexer._triton.kpool_compress",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.update_compact_kpool_fast",),
        ),
    ),
    include_by_default=False,
)
OPERATIONS = (*ASCENDC_OPERATIONS, *LIGHTNING_INDEXER_OPERATIONS, *CANN_OPERATIONS, KPOOL)


def quant_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_dequant_scale: torch.Tensor,
    key_dequant_scale: torch.Tensor,
    metadata: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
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
        q_cu_seq_lens[1:],
        key_seq_lengths,
        block_table,
        selected_count,
        cmp_ratio,
    )


QLI_HEADS_PER_KV = 64


def quant_lightning_indexer_metadata(
    key: torch.Tensor,
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sparse_count: int,
    *,
    num_heads_q: int | None = None,
    cmp_ratio: int = 1,
) -> torch.Tensor:
    """Produce the device metadata consumed by the packed quantized indexer."""
    return _METADATA.get_prepared().function(
        key.size(-2) * QLI_HEADS_PER_KV if num_heads_q is None else num_heads_q,
        key.size(-2),
        key.size(-1),
        q_cu_seq_lens[1:],
        kv_seq_lens,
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
    q_cu_seq_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    selected_count: int,
) -> torch.Tensor:
    return _LIGHTNING_INDEXER.get_prepared().function(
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
    )


def pool_key_indexer(
    query: torch.Tensor,
    pool_key: torch.Tensor,
    weights: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk: int,
    pool_size: int,
) -> torch.Tensor:
    if pool_key.shape[2:] != (1, 128) or not pool_key.numel():
        raise ValueError("pool_key must have shape [block_num, block_size, 1, 128]")
    if block_table.ndim != 2:
        raise ValueError("pool indexer requires a two-dimensional block table")
    if any(t.device != query.device for t in (pool_key, weights, kv_seq_lens, block_table)):
        raise ValueError("all inputs must be on the same NPU device")
    indices: torch.Tensor
    indices, _ = _POOL_KEY_INDEXER.get_prepared().function(
        query,
        pool_key,
        (weights * (query.size(2) ** -0.5)).to(query.dtype),
        kv_seq_lens.remainder(pool_size),
        actual_seq_k=kv_seq_lens.div(pool_size, rounding_mode="floor"),
        block_table=block_table.int().contiguous(),
        layout_k="PA_BBND",
        topk=topk,
        pool_size=pool_size,
    )
    return indices.reshape(*query.shape[:2], -1)


def update_compact_kpool_fast(
    raw_k: torch.Tensor,
    gate_scores: torch.Tensor,
    valid_rows: torch.Tensor,
    positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    tail_cache: torch.Tensor,
    tail_ids: torch.Tensor,
    block_table: torch.Tensor,
    ape: torch.Tensor,
) -> None:
    """Update completed compressed blocks and the unfinished KPool tail."""
    KPOOL.get_prepared().function(
        raw_k, gate_scores, valid_rows, positions, compressed_cache, tail_cache, tail_ids, block_table, ape
    )

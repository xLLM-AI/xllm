# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Ascend kernels for DeepSeek V4.1 compressed and sliding-window attention."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch


TILELANG_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name.rstrip("_")),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsv41.tilelang",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "tilelang", "triton"),
                implementations=(f"npu.tilelang.{name}",),
            ),
        ),
    )
    for name, mutates in (
        ("v41_partial_rope_", ("value",)),
        ("v41_swa_rope_cache_", ("value", "cache")),
        ("v41_index_key_transform", ()),
        ("v41_index_query_quant", ()),
        ("v41_c2_pool_norm", ()),
        ("v41_c2_decode_pool_norm", ()),
    )
)
(_PARTIAL_ROPE, _SWA_ROPE_CACHE, _INDEX_KEY_TRANSFORM, _INDEX_QUERY_QUANT, _C2_POOL_NORM, _C2_DECODE_POOL_NORM) = (
    TILELANG_OPERATIONS
)


def v41_partial_rope_(
    value: torch.Tensor, cos: torch.Tensor, signed_sin: torch.Tensor, swap_offsets: torch.Tensor, inverse: bool
) -> None:
    """Partial BF16 rotary embedding, token-major rows with head dimension 128 or 512."""
    _PARTIAL_ROPE.get_prepared().function(value, cos, signed_sin, swap_offsets, inverse)


def v41_swa_rope_cache_(
    value: torch.Tensor,
    cos: torch.Tensor,
    signed_sin: torch.Tensor,
    swap_offsets: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    """Rotate BF16 KV rows and write each valid slot into the SWA cache."""
    _SWA_ROPE_CACHE.get_prepared().function(value, cos, signed_sin, swap_offsets, slots, cache)


def v41_index_key_transform(key: torch.Tensor, weight: torch.Tensor, cos_sin: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize and rotate BF16 index keys with head dimension 128."""
    return _INDEX_KEY_TRANSFORM.get_prepared().function(key, weight, cos_sin, eps)


def v41_index_query_quant(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 32 or 64 BF16 index query heads to INT8 with per-head FP16 scales."""
    return _INDEX_QUERY_QUANT.get_prepared().function(query)


def v41_c2_pool_norm(kv: torch.Tensor, scores: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Pool two C2 members and normalize each 512-element BF16 row."""
    return _C2_POOL_NORM.get_prepared().function(kv, scores, weight, eps)


def v41_c2_decode_pool_norm(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_kv: torch.Tensor,
    state_scores: torch.Tensor,
    previous_rows: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Pool current and previous C2 members selected by decode row indices."""
    return _C2_DECODE_POOL_NORM.get_prepared().function(kv, scores, state_kv, state_scores, previous_rows, weight, eps)


TRITON_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsv41.triton",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "triton"),
                implementations=(f"npu.triton.{name}",),
            ),
        ),
    )
    for name, mutates in (
        ("v41_private_swa_metadata", ()),
        ("v41_pack_private_swa", ("cache",)),
        ("v41_split_packed_projection", ()),
        ("v41_pack_prefill_swa", ()),
    )
)
(_PRIVATE_SWA_METADATA, _PACK_PRIVATE_SWA, _SPLIT_PACKED_PROJECTION, _PACK_PREFILL_SWA) = TRITON_OPERATIONS
ASCENDC_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, (), False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.dsv41.ascendc",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.ascendc.{name}",),
            ),
        ),
    )
    for name in (
        "quant_lightning_indexer_v2_metadata",
        "quant_lightning_indexer_v2",
        "quant_sparse_lightning_indexer_metadata",
        "quant_lightning_indexer_v3",
        "sparse_flash_mla_metadata",
        "sparse_flash_mla",
    )
)
(_INDEXER_METADATA, _INDEXER, _SPARSE_INDEXER_METADATA, _INDEXER_V3, _SPARSE_FLASH_MLA_METADATA, _SPARSE_FLASH_MLA) = (
    ASCENDC_OPERATIONS
)
OPERATIONS = TILELANG_OPERATIONS + TRITON_OPERATIONS + ASCENDC_OPERATIONS


def private_swa_metadata(
    seq_lens: torch.Tensor, table: torch.Tensor, width: int, window: int, block: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _PRIVATE_SWA_METADATA.get_prepared().function(seq_lens, table, width, window, block)


def pack_private_swa(ring: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    return _PACK_PRIVATE_SWA.get_prepared().function(ring, kv, slots, cache)


def split_packed_projection(packed: torch.Tensor, query_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _SPLIT_PACKED_PROJECTION.get_prepared().function(packed, query_width)


def pack_prefill_swa(
    kv: torch.Tensor, ring: torch.Tensor, table: torch.Tensor, descriptors: torch.Tensor
) -> torch.Tensor:
    return _PACK_PREFILL_SWA.get_prepared().function(kv, ring, table, descriptors)

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Engram embedding kernel contracts."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch


TRITON_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.engram.triton",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "triton"),
                implementations=(f"npu.triton.{name}",),
            ),
        ),
    )
    for name, mutates in (
        ("engram_prepare_unit_query_hash", ()),
        ("engram_write_unit_query_history", ("cache",)),
        ("engram_hash_rows", ()),
        ("engram_lookup_int8", ()),
        ("engram_gate", ()),
    )
)
(_PREPARE_UNIT_QUERY_HASH, _WRITE_UNIT_QUERY_HISTORY, _HASH_ROWS, _LOOKUP_INT8, _ENGRAM_GATE) = TRITON_OPERATIONS
OPERATIONS = TRITON_OPERATIONS


def has_a3_engram_gate() -> bool:
    return (
        current_platform.is_npu()
        and find_spec("triton") is not None
        and current_platform.get_ascend_soc_generation(resolve_ambiguous=True) == "a3"
    )


def prepare_unit_query_hash(
    ids: torch.Tensor,
    positions: torch.Tensor,
    dead: torch.Tensor,
    slots: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    token_map: torch.Tensor,
    ngram: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _PREPARE_UNIT_QUERY_HASH.get_prepared().function(
        ids, positions, dead, slots, blocks, block_size, token_map, ngram
    )


def write_unit_query_history(cache: torch.Tensor, compressed: torch.Tensor, slots: torch.Tensor) -> None:
    return _WRITE_UNIT_QUERY_HISTORY.get_prepared().function(cache, compressed, slots)


def hash_rows(
    compressed_ids: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    starts: torch.Tensor,
    history: torch.Tensor | None,
    block_table: torch.Tensor | None,
    block_size: int,
    replay: torch.Tensor | None,
    replay_rows: torch.Tensor | None,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    return _HASH_ROWS.get_prepared().function(
        compressed_ids,
        positions,
        requests,
        starts,
        history,
        block_table,
        block_size,
        replay,
        replay_rows,
        multipliers,
        primes,
        offsets,
        pad_id,
    )


def lookup_int8(
    indices: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    head_start: int,
    local_heads: int,
    vocab_start: int,
    vocab_end: int,
    width: int,
    quant_block: int,
    *,
    mapped_host: bool = False,
    e8m0: bool,
) -> torch.Tensor:
    return _LOOKUP_INT8.get_prepared().function(
        indices,
        weight,
        scale,
        head_start,
        local_heads,
        vocab_start,
        vocab_end,
        width,
        quant_block,
        mapped_host=mapped_host,
        e8m0=e8m0,
    )


def engram_gate(
    residual: torch.Tensor,
    gate_hidden: torch.Tensor,
    projected: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float,
    clamp: float,
) -> torch.Tensor:
    return _ENGRAM_GATE.get_prepared().function(
        residual, gate_hidden, projected, query_weight, key_weight, mask, eps, clamp
    )

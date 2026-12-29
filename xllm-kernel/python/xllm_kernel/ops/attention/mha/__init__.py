# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Dense, non-causal multi-head attention for batched and packed sequences."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

AttentionType = Literal["joint", "self", "cross"]


def _operation(name: str, numerical_mode: str) -> Operation:
    return Operation(
        OpContract(name, 1, (), False, numerical_mode),
        (
            BackendModule(
                module="xllm_kernel.ops.attention.mha.torch",
                platform=PlatformEnum.NPU,
                requires=("torch_npu",),
                implementations=(f"npu.torch.{name}",),
            ),
        ),
        include_by_default=False,
    )


FUSION_ATTENTION = _operation("fusion_attention", "dense_attention")
PACKED_ATTENTION = _operation("packed_attention", "segmented_tnd_attention")
OPERATIONS = (FUSION_ATTENTION, PACKED_ATTENTION)


def fusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    attention_type: AttentionType = "joint",
) -> torch.Tensor:
    """Attend over [batch, tokens, heads, head_dim] tensors with a default scale of 1/sqrt(head_dim)."""
    return FUSION_ATTENTION.get_prepared().function(query, key, value, scale=scale, attention_type=attention_type)


def packed_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sequence_ends: list[int],
) -> torch.Tensor:
    """Attend within each TND segment using the same cumulative ends for Q and KV."""
    return PACKED_ATTENTION.get_prepared().function(query, key, value, sequence_ends)

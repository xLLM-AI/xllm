# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Dense Ascend attention for diffusion transformers."""

from typing import Literal

import torch


def fusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    layout: Literal["BSND", "BNSD"] = "BSND",
) -> torch.Tensor:
    """Attend over the unmasked sequence while preserving the input layout."""
    return torch.ops.npu.npu_fusion_attention(
        query,
        key,
        value,
        head_num=query.size(2 if layout == "BSND" else 1),
        input_layout=layout,
        scale=scale,
        pre_tockens=65535,
        next_tockens=65535,
    )[0]


def packed_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sequence_ends: list[int],
) -> torch.Tensor:
    """Attend within each TND sequence, excluding parallel padding from live rows."""
    return torch.ops.npu.npu_fused_infer_attention_score(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        actual_seq_lengths=sequence_ends,
        actual_seq_lengths_kv=sequence_ends,
        num_heads=query.size(1),
        num_key_value_heads=key.size(1),
        scale=query.size(-1) ** -0.5,
        input_layout="TND",
    )[0]

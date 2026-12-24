# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Head geometry and gather-table preparation shared by the mRoPE backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

HEAD_SIZE, ROPE_DIM = 256, 64
GATHER_PAD_DIM = (3 * ROPE_DIM + 127) // 128 * 128
COMPILE_MAX_TOKENS = 100_000_000
VEC_NUM = 2

ALL_HEAD_CONFIGS = sorted(
    {
        (q // tp, max(kv // tp, 1))
        for q, kv in ((8, 2), (16, 4), (24, 4), (16, 2), (32, 2))
        for tp in (1, 2, 4, 8, 16)
        if q % tp == 0
    },
    reverse=True,
)


def _validate_mrope_section(mrope_section: Sequence[int]) -> None:
    if len(mrope_section) != 3:
        raise ValueError(f"mrope_section must have 3 items [t, h, w], got {mrope_section}")
    if any(section < 0 for section in mrope_section):
        raise ValueError(f"mrope_section values must be >= 0, got {mrope_section}")
    if sum(mrope_section) != ROPE_DIM // 2:
        raise ValueError(f"mrope_section must sum to {ROPE_DIM // 2}, got {mrope_section}")


def build_split_qkv_rmsnorm_mrope_gather_pattern(
    mrope_section: Sequence[int], is_interleaved: bool, device: torch.device
) -> torch.Tensor:
    """Map packed [T cos/sin | H cos/sin | W cos/sin] rows to BF16 byte offsets."""
    import torch

    _validate_mrope_section(mrope_section)
    t, h, w = mrope_section
    if is_interleaved:
        axes = [0] * (ROPE_DIM // 2)
        for axis, count in ((1, h), (2, w)):
            for i in range(axis, min(3 * count, len(axes)), 3):
                axes[i] = axis
    else:
        axes = [0] * t + [1] * h + [2] * w
    cos = [2 * (axis * ROPE_DIM + i) for i, axis in enumerate(axes)]
    pattern = cos + [offset + ROPE_DIM for offset in cos] + [0] * (GATHER_PAD_DIM - ROPE_DIM)
    return torch.tensor(pattern, dtype=torch.int32, device=device).view(torch.uint32)

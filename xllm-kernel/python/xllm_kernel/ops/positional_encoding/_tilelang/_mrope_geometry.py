# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Head geometry and gather-table preparation shared by the mRoPE backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

SUPPORTED_HEAD_SPECS = ((256, 64),)
COMPILE_MAX_TOKENS = 100_000_000
VEC_NUM = 2

MODEL_HEAD_CONFIGS = ((8, 2), (16, 4), (24, 4), (16, 2), (32, 2))
SUPPORTED_TP_SIZES = (1, 2, 4, 8, 16)
ALL_HEAD_CONFIGS = sorted(
    {
        (q // tp, max(1, kv // tp))
        for q, kv in MODEL_HEAD_CONFIGS
        for tp in SUPPORTED_TP_SIZES
        if q % tp == 0 and (kv % tp == 0 or tp % kv == 0)
    },
    reverse=True,
)


def mrope_rotary_dim(mrope_section: tuple[int, ...]) -> int:
    if len(mrope_section) != 3 or min(mrope_section) < 0:
        raise ValueError(f"Expected three nonnegative mRoPE sections, got {mrope_section}")
    return 2 * sum(mrope_section)


def build_mrope_gather_pattern_merged(
    *,
    mrope_section: tuple[int, int, int],
    is_interleaved: bool,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    import torch

    t_len, h_len, w_len = mrope_section
    half_rope_dim = sum(mrope_section)
    rope_dim = 2 * half_rope_dim
    gather_pad_dim = ((3 * rope_dim + 127) // 128) * 128
    if is_interleaved:
        axes = [0] * half_rope_dim
        for axis, length in ((1, h_len), (2, w_len)):
            for i in range(axis, min(3 * length, half_rope_dim), 3):
                axes[i] = axis
    else:
        axes = [0] * t_len + [1] * h_len + [2] * w_len

    # Byte offsets into three packed BF16 [cos | sin] tables.
    offsets = [2 * (axis * rope_dim + i) for i, axis in enumerate(axes)]
    pattern = torch.tensor(
        offsets + [offset + rope_dim for offset in offsets] + [0] * (gather_pad_dim - rope_dim),
        dtype=torch.int32,
        device="cpu",
    )
    return pattern.to(device).view(torch.uint32)

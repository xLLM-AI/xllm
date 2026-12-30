# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Pack BSND storage into scaled, zero-padded BNSD buffers for LASER."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_kernel(
    source: tl.tensor,
    output: tl.tensor,
    tokens: tl.tensor,
    padded: tl.tensor,
    heads: tl.constexpr,
    is_value: tl.constexpr,
    scale: tl.constexpr,
) -> None:
    head = tl.program_id(1)
    row = tl.program_id(0) * 64 + tl.arange(0, 64)[:, None]
    column = tl.arange(0, 128)[None, :]
    offset = (row * heads + head) * 128 + column
    data = tl.load(source + offset, row < tokens, 0).to(tl.float32)
    # Match the BF16 division before MindIE-SD converts only V to FP16.
    scaled = (data * (1.0 / scale)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    dest = output + (head * padded + row) * 128 + column
    if is_value:
        tl.store(dest, scaled.to(tl.float32).to(tl.float16, fp_downcast_rounding="rtne"))
    else:
        tl.store(dest, scaled)


def _pack(tensor: torch.Tensor, padded: int, *, input_scale: float, is_value: bool = False) -> torch.Tensor:
    batch, heads, tokens, dim = tensor.shape
    dtype = torch.float16 if is_value else tensor.dtype
    output = torch.empty((batch, heads, padded, dim), device=tensor.device, dtype=dtype)
    _pack_kernel[(padded // 64, heads)](
        tensor, output, tokens, padded, heads, is_value, input_scale, num_warps=8, enable_fp_fusion=False
    )
    return output

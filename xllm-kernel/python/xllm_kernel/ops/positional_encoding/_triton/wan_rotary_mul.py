# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Interleaved Wan RoPE with FP32 arithmetic and a single BF16 store."""

import torch
import triton
import triton.language as tl


@triton.jit
def _wan_rotary_kernel(
    value: tl.tensor,
    cosine: tl.tensor,
    sine: tl.tensor,
    output: tl.tensor,
    batch_stride: tl.constexpr,
    token_stride: tl.constexpr,
    head_stride: tl.constexpr,
    cosine_stride: tl.constexpr,
    sine_stride: tl.constexpr,
    tokens: tl.constexpr,
    heads: tl.constexpr,
    block_tokens: tl.constexpr,
    block_heads: tl.constexpr,
) -> None:
    token = tl.program_id(0) * block_tokens + tl.arange(0, block_tokens)[:, None, None]
    head = tl.program_id(1) * block_heads + tl.arange(0, block_heads)[None, :, None]
    batch = tl.program_id(2)
    column = tl.arange(0, 128)[None, None, :]
    valid = (token < tokens) & (head < heads)
    offset = batch * batch_stride + token * token_stride + head * head_stride + column
    values = tl.load(value + offset, valid, 0).to(tl.float32)
    flat = tl.reshape(values, (block_tokens * block_heads, 128))
    swapped = tl.gather(
        flat, tl.broadcast_to(tl.arange(0, 128)[None, :] ^ 1, (block_tokens * block_heads, 128)), axis=1
    )
    swapped = tl.reshape(swapped, (block_tokens, block_heads, 128))
    rotated = tl.where(column % 2 == 0, -swapped, swapped)
    cos = tl.load(cosine + token * cosine_stride + column, token < tokens, 0)
    sin = tl.load(sine + token * sine_stride + column, token < tokens, 0)
    # Do not fuse the multiply/add or round the coefficients to BF16.
    result = values * cos + rotated * sin
    output_offset = ((batch * tokens + token) * heads + head) * 128 + column
    tl.store(output + output_offset, result.to(tl.bfloat16, fp_downcast_rounding="rtne"), valid)


def wan_rotary_mul(value: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cosine, sine = rotary
    if (
        value.device.type != "npu"
        or value.dtype != torch.bfloat16
        or value.ndim != 4
        or value.shape[-1] != 128
        or value.numel() == 0
        or value.stride(-1) != 1
    ):
        raise ValueError("Wan RoPE requires nonempty BF16 NPU [B,T,H,128] with unit last stride")
    if any(
        table.shape != (1, value.shape[1], 1, 128)
        or table.device != value.device
        or table.dtype != torch.float32
        or table.stride(-1) != 1
        for table in (cosine, sine)
    ):
        raise ValueError("Wan RoPE requires FP32 [1,T,1,128] tables on the input device with unit last stride")
    output = torch.empty(value.shape, device=value.device, dtype=value.dtype)
    _wan_rotary_kernel[(triton.cdiv(value.shape[1], 4), triton.cdiv(value.shape[2], 8), value.shape[0])](
        value,
        cosine,
        sine,
        output,
        value.stride(0),
        value.stride(1),
        value.stride(2),
        cosine.stride(1),
        sine.stride(1),
        value.shape[1],
        value.shape[2],
        4,
        8,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output

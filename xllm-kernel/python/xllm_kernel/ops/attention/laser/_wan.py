# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan2.1 dense self-attention on Ascend 910B2 with MindIE-SD 3.3.4."""

import torch
import triton
import triton.language as tl
from mindiesd.layers import _custom_ops
from mindiesd.layers.flash_attn.ascend_laser_attention import MAX_TOKEN, AscendLaserAttention

from .mindiesd import _INPUT_SCALE, laser_attention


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


def _pack(tensor: torch.Tensor, padded: int, *, is_value: bool = False) -> torch.Tensor:
    batch, heads, tokens, dim = tensor.shape
    dtype = torch.float16 if is_value else tensor.dtype
    output = torch.empty((batch, heads, padded, dim), device=tensor.device, dtype=dtype)
    _pack_kernel[(padded // 64, heads)](
        tensor, output, tokens, padded, heads, is_value, _INPUT_SCALE, num_warps=8, enable_fp_fusion=False
    )
    return output


def packed_laser_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    batch, heads, tokens, dim = query.shape
    if (
        batch != 1
        or heads not in (5, 10)
        or dim != 128
        or not 4096 <= tokens <= 219600
        or any(
            tensor.dtype != torch.bfloat16 or tensor.shape != query.shape or not tensor.transpose(1, 2).is_contiguous()
            for tensor in (query, key, value)
        )
    ):
        return laser_attention(query, key, value, scale)

    # attention_forward infers KV length from shape. Pass the real suffix
    # length to the SDK op so padded keys are excluded from the softmax.
    padding = -tokens % 256
    padded = tokens + padding
    _, output = _custom_ops.laser_attention(
        _pack(query, padded),
        _pack(key, padded),
        _pack(value, padded, is_value=True),
        scale_value=scale * _INPUT_SCALE**2,
        head_num=heads,
        pre_tokens=padding or MAX_TOKEN,
    )
    return AscendLaserAttention.la_postprocess_output(output, query.dtype, tokens, dim) * _INPUT_SCALE

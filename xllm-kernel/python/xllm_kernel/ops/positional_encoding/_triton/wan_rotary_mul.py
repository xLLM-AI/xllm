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
    num_token: tl.constexpr,
    num_head_per_group: tl.constexpr,
    num_token_per_block: tl.constexpr,
    num_head_per_block: tl.constexpr,
    num_output_partition: tl.constexpr,
) -> None:
    token = tl.program_id(0) * num_token_per_block + tl.arange(0, num_token_per_block)[:, None, None]
    head_in_group = tl.program_id(1) * num_head_per_block + tl.arange(0, num_head_per_block)[None, :, None]
    batch = tl.program_id(2) // num_output_partition
    output_partition_id = tl.program_id(2) % num_output_partition
    column = tl.arange(0, 128)[None, None, :]
    valid = (token < num_token) & (head_in_group < num_head_per_group)
    input_offset = (
        batch * batch_stride
        + token * token_stride
        + (output_partition_id * num_head_per_group + head_in_group) * head_stride
        + column
    )
    values = tl.load(value + input_offset, valid, 0).to(tl.float32)
    flat = tl.reshape(values, (num_token_per_block * num_head_per_block, 128))
    swapped = tl.gather(
        flat, tl.broadcast_to(tl.arange(0, 128)[None, :] ^ 1, (num_token_per_block * num_head_per_block, 128)), axis=1
    )
    swapped = tl.reshape(swapped, (num_token_per_block, num_head_per_block, 128))
    rotated = tl.where(column % 2 == 0, -swapped, swapped)
    cos = tl.load(cosine + token * cosine_stride + column, token < num_token, 0)
    sin = tl.load(sine + token * sine_stride + column, token < num_token, 0)
    # Do not fuse the multiply/add or round the coefficients to BF16.
    result = values * cos + rotated * sin
    output_offset = ((tl.program_id(2) * num_token + token) * num_head_per_group + head_in_group) * 128 + column
    tl.store(output + output_offset, result.to(tl.bfloat16, fp_downcast_rounding="rtne"), valid)


def wan_rotary_mul(value: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor], *, sp_size: int = 1) -> torch.Tensor:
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
    if sp_size < 1 or value.size(2) % sp_size:
        raise ValueError("Wan RoPE heads must be divisible by a positive SP size")
    # Each output partition holds one head group. Batched videos keep all heads together per video.
    num_output_partition = sp_size if value.size(0) == 1 else 1
    num_head_per_group = value.size(2) // num_output_partition
    num_head_per_block = min(num_head_per_group, 10) if num_output_partition > 1 else 8
    output = torch.empty(value.shape, device=value.device, dtype=value.dtype)
    grid = (
        triton.cdiv(value.shape[1], 4),
        triton.cdiv(num_head_per_group, num_head_per_block),
        value.shape[0] * num_output_partition,
    )
    _wan_rotary_kernel[grid](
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
        num_head_per_group,
        4,
        num_head_per_block,
        num_output_partition,
        num_warps=8,
        enable_fp_fusion=False,
    )
    if num_output_partition == 1:
        return output
    # The exchange's transpose(0, 2) now recovers contiguous send buffers.
    return output.view(num_output_partition, value.size(1), 1, num_head_per_group * 128).transpose(0, 2)

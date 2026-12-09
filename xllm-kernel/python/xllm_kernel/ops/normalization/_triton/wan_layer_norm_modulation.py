# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Wan FP32 LayerNorm and fused modulation with original BF16 rounding."""

import torch
import triton
import triton.language as tl

from xllm_kernel.ops.normalization import WAN_LAYER_NORM_MODULATION_CONTRACT
from xllm_kernel.ops.normalization._triton._validation import _validate_hidden, _validate_modulation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel


@triton.jit
def _modulation_kernel(
    normalized: tl.tensor,
    output: tl.tensor,
    scale: tl.tensor,
    shift: tl.tensor,
    scale_batch_stride: tl.tensor,
    shift_batch_stride: tl.tensor,
    tokens: tl.tensor,
    width: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    batch = tl.program_id(1)
    column = tl.arange(0, block_size)
    valid = column < width
    values = tl.load(normalized + (batch * tokens + token) * width + column, valid, 0)
    scales = tl.load(scale + batch * scale_batch_stride + column, valid, 0)
    shifts = tl.load(shift + batch * shift_batch_stride + column, valid, 0)
    result = values * (1.0 + scales) + shifts
    tl.store(
        output + (batch * tokens + token) * width + column,
        result.to(tl.bfloat16, fp_downcast_rounding="rtne"),
        valid,
    )


@register_kernel(
    name="npu.triton.wan_layer_norm_modulation",
    platform=PlatformEnum.NPU,
    execution_modes=("eager",),
    input_domain="BF16 NPU BSH, CANN FP32 non-affine LayerNorm, FP32 B1H scale/shift; unit last strides.",
    solution="triton",
    variant="jit",
    binding="python",
    contract=WAN_LAYER_NORM_MODULATION_CONTRACT,
)
def wan_layer_norm_modulation(
    hidden: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    _validate_hidden(hidden)
    _validate_modulation(hidden, scale)
    _validate_modulation(hidden, shift)
    batch, tokens, width = hidden.shape
    # Keep CANN's FP32 reduction and normalization rounding. A different
    # reduction order crosses BF16 midpoints and changes Wan's denoising path.
    normalized = torch.nn.functional.layer_norm(hidden.float(), (width,), eps=eps)
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    _modulation_kernel[(tokens, batch)](
        normalized,
        output,
        scale,
        shift,
        scale.stride(0),
        shift.stride(0),
        tokens,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output

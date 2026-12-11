# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Triton launchers and registration for positional encoding."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import triton

    from xllm_kernel.ops.positional_encoding import (
        FUSED_QK_NORM_ROPE_CONTRACT,
        RMS_NORM_ROTARY_CONTRACT,
        WAN_ROTARY_MUL_CONTRACT,
    )
    from xllm_kernel.ops.positional_encoding._triton._partial_rotary import _rotary_kernel
    from xllm_kernel.ops.positional_encoding._triton._rope import split_qkv_rmsnorm_rope
    from xllm_kernel.ops.positional_encoding._triton.wan_rotary_mul import wan_rotary_mul

    register_kernel(
        name="npu.triton.wan_rotary_mul",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="BF16 NPU [B,T,H,128] with FP32 [1,T,1,128] cosine and sine tables.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=WAN_ROTARY_MUL_CONTRACT,
    )(wan_rotary_mul)

    register_kernel(
        name="npu.triton.fused_qk_norm_rope",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Packed NPU QKV and half-style rotary cache for per-head RMSNorm.",
        solution="triton",
        binding="python",
        contract=FUSED_QK_NORM_ROPE_CONTRACT,
    )(split_qkv_rmsnorm_rope)

    @register_kernel(
        name="npu.triton.rms_norm_rotary",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="BF16 NPU [1, tokens, heads, 128] with gathered cosine and sine tables of width 96.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=RMS_NORM_ROTARY_CONTRACT,
    )
    def rms_norm_rotary(
        projected: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        rotary: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Normalize width-128 heads and rotate the leading 96 channels."""
        cosine, sine = rotary
        if (
            projected.device.type != "npu"
            or projected.dtype != torch.bfloat16
            or projected.ndim != 4
            or projected.shape[0] != 1
            or projected.shape[-1] != 128
            or projected.numel() == 0
        ):
            raise ValueError("RMSNorm with partial RoPE requires nonempty BF16 NPU [1, tokens, heads, 128]")
        if (
            weight.shape != (128,)
            or cosine.shape != (projected.shape[1], 96)
            or sine.shape != cosine.shape
            or any(
                value.device != projected.device or value.dtype != projected.dtype or value.stride(-1) != 1
                for value in (weight, cosine, sine)
            )
        ):
            raise ValueError("RMSNorm weight and RoPE tables must match the projection layout, dtype and device")
        states, _ = torch.ops.npu.npu_rms_norm(projected[0], weight, epsilon=eps)
        tokens, heads, head_size = states.shape
        output = states.new_empty(states.shape)
        _rotary_kernel[(tokens,)](
            states,
            cosine,
            sine,
            output,
            states.stride(0),
            states.stride(1),
            cosine.stride(0),
            sine.stride(0),
            heads,
            head_size,
            cosine.size(-1) // 2,
            triton.next_power_of_2(heads),
            num_warps=8,
            enable_fp_fusion=False,
        )
        return output.unsqueeze(0)

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare the package-owned AscendC in-place partial rotary operator."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    from xllm_kernel import _ascendc_opp  # noqa: F401
    from xllm_kernel.ops.positional_encoding import INPLACE_PARTIAL_ROTARY_MUL_CONTRACT

    native_rotary_mul = getattr(torch.ops.xllm_ops, "npu_inplace_partial_rotary_mul", None)
    if native_rotary_mul is None:
        torch.ops.xllm_kernel.prepare_inplace_partial_rotary_mul()
        _inplace_partial_rotary_mul = torch.ops.xllm_kernel.inplace_partial_rotary_mul.default
    else:
        _native_rotary_mul = native_rotary_mul.default

        def _inplace_partial_rotary_mul(
            value: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, start: int, end: int
        ) -> None:
            _native_rotary_mul(value, cosine, sine, "interleave", [start, end])

    register_kernel(
        name="npu.ascendc.inplace_partial_rotary_mul",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="4D FP16, BF16 or FP32 NPU ND tensors with an even-width rotary slice.",
        solution="ascendc",
        binding="aclnn",
        contract=INPLACE_PARTIAL_ROTARY_MUL_CONTRACT,
    )(_inplace_partial_rotary_mul)

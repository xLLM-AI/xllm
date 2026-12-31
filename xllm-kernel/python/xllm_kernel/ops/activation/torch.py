# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""PyTorch and TorchNPU activation implementations."""

from __future__ import annotations

from xllm_kernel.ops.activation import CLIPPED_SWIGLU, CLIPPED_SWIGLU_WITH_BIAS, CONTRACT, SWIGLU_W4A8
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import torch_npu

    _npu_swiglu = torch_npu.npu_swiglu

    @register_kernel(
        name="npu.torch.silu_and_mul.torch_npu",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Contiguous NPU tensors; see operation module for the exact signature.",
        solution="torch",
        binding="torch_npu",
        priority=20,
        contract=CONTRACT,
    )
    def silu_and_mul(value: torch.Tensor) -> torch.Tensor:
        return _npu_swiglu(value, dim=-1)

    @register_kernel(
        name=CLIPPED_SWIGLU.implementations[0],
        contract=CLIPPED_SWIGLU.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Gate and up channels concatenated on the last dimension.",
        solution="torch",
        binding="torch_npu",
    )
    def clipped_swiglu(value: torch.Tensor, limit: float) -> torch.Tensor:
        return torch_npu.npu_clipped_swiglu(
            value.float(),
            dim=-1,
            alpha=1.0,
            limit=limit,
            bias=0.0,
            interleaved=False,
        )

    @register_kernel(
        name=CLIPPED_SWIGLU_WITH_BIAS.implementations[0],
        contract=CLIPPED_SWIGLU_WITH_BIAS.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Non-interleaved gate and up channels concatenated on the last dimension.",
        solution="torch",
        binding="torch_npu",
    )
    def clipped_swiglu_with_bias(value: torch.Tensor, *, alpha: float, limit: float, bias: float) -> torch.Tensor:
        return torch.ops.npu.npu_clipped_swiglu(value, dim=-1, alpha=alpha, limit=limit, bias=bias, interleaved=False)

    @register_kernel(
        name=SWIGLU_W4A8.implementations[0],
        contract=SWIGLU_W4A8.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="W4A8 expert gate and up channels concatenated on the last dimension.",
        solution="torch",
        binding="torch",
    )
    def swiglu_w4a8(value: torch.Tensor, limit: float) -> torch.Tensor:
        gate, up = value.chunk(2, dim=-1)
        gate, up = gate.float(), up.float()
        if 0.0 < limit < 1_000_000.0:
            gate = gate.clamp_max(limit)
            up = up.clamp(min=-limit, max=limit)
        # The legacy npu_silu path initializes ACL graph compilation through TVM,
        # which conflicts with TileLang in a model worker.
        return (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)

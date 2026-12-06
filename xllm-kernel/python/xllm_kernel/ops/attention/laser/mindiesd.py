# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""MindIE-SD dense attention with an explicit Laser selection."""

import torch
from mindiesd import attention_forward

from xllm_kernel.ops.attention.laser import OPERATION
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

_INPUT_SCALE = 256.0


@register_kernel(
    name="npu.mindiesd.laser_attention",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Dense FP16/BF16 BNSD attention with head dimension at most 128.",
    priority=-1,
    solution="mindiesd",
    binding="mindiesd.attention_forward",
    contract=OPERATION.contract,
)
def laser_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    # The SDK stores unscaled QK and V in FP16. H3's BF16 outliers overflow
    # that workspace; binary rescaling preserves the attention formula.
    # Keep xLLM's prepared choice independent of another application's SDK
    # environment. The SDK owns short-sequence and platform dispatch.
    output = attention_forward(
        query / _INPUT_SCALE,
        key / _INPUT_SCALE,
        value / _INPUT_SCALE,
        scale=scale * _INPUT_SCALE**2,
        head_first=True,
        opt_mode="manual",
        op_type="ascend_laser_attention",
        layout="BNSD",
        use_env_override=False,
    )
    return output * _INPUT_SCALE

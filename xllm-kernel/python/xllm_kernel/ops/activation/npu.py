# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Ascend activation operators with model-specific precision contracts."""

import torch


def clipped_swiglu_with_bias(value: torch.Tensor, *, alpha: float, limit: float, bias: float) -> torch.Tensor:
    """Keep the input precision for the affine, non-interleaved MiniMax activation."""
    return torch.ops.npu.npu_clipped_swiglu(value, dim=-1, alpha=alpha, limit=limit, bias=bias, interleaved=False)


def swiglu_w4a8(value: torch.Tensor, limit: float, *, graph_mode: bool) -> torch.Tensor:
    """Apply FP32 clipping before the BF16 intermediate quantization in W4A8 experts."""
    import torch_npu

    gate, up = value.chunk(2, dim=-1)
    gate, up = gate.float(), up.float()
    if 0.0 < limit < 1_000_000.0:
        gate = gate.clamp_max(limit)
        up = up.clamp(min=-limit, max=limit)
    silu = torch.nn.functional.silu if graph_mode else torch_npu.npu_silu
    return (silu(gate) * up).to(torch.bfloat16)

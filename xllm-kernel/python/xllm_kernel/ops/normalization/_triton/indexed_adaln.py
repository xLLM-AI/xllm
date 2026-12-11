# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""910B token-wise residual and mean-square operations for MiniMax-H3 AdaLN."""

import torch
import triton
import triton.language as tl


@triton.jit
def round_to_bf16(values: tl.tensor) -> tl.tensor:
    return values.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _minimax_h3_residual_mean_square_kernel(
    hidden: tl.tensor,
    residual: tl.tensor,
    means: tl.tensor,
    indices: tl.tensor,
    gate: tl.tensor,
    branch: tl.tensor,
    hidden_stride: tl.tensor,
    gate_stride: tl.tensor,
    branch_stride: tl.tensor,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if gate is not None:
        index = tl.load(indices + row)
    squares = tl.full((2048,), 0, tl.float32)
    for chunk in tl.static_range(3):
        column = chunk * 2048 + tl.arange(0, 2048)
        valid = column < 5376
        values = tl.load(hidden + row * hidden_stride + column, valid, 0).to(tl.float32)
        if gate is not None:
            gates = tl.load(gate + index * gate_stride + column, valid, 0).to(tl.float32)
            branches = tl.load(branch + row * branch_stride + column, valid, 0).to(tl.float32)
            values = round_to_bf16(values + round_to_bf16(gates * branches))
            tl.store(residual + row * 5376 + column, values, valid)
        squares += values * values
    # Match CANN's FP32 reduction order for the supported 910B row shapes.
    lanes = tl.sum(tl.reshape(squares, (32, 64)), axis=0)
    tl.store(means + row, tl.sum(lanes, axis=0) * (1.0 / 5376))


def minimax_h3_residual_mean_square(
    hidden: torch.Tensor, indices: torch.Tensor, gate: torch.Tensor | None, branch: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = hidden.size(1)
    residual = hidden.new_empty(hidden.shape) if gate is not None else hidden
    means = hidden.new_empty((tokens,), dtype=torch.float32)
    _minimax_h3_residual_mean_square_kernel[(tokens,)](
        hidden,
        residual,
        means,
        indices,
        gate,
        branch,
        hidden.stride(1),
        gate.stride(0) if gate is not None else 0,
        branch.stride(1) if branch is not None else 0,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return residual, means

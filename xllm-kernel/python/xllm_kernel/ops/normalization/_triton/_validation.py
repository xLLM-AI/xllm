# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Shared input contracts for Wan normalization and residual kernels."""

import torch


def _validate_hidden(hidden: torch.Tensor) -> None:
    if (
        hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 3
        or hidden.numel() == 0
        or hidden.stride(-1) != 1
    ):
        raise ValueError("Wan fusion requires nonempty BF16 NPU [batch, tokens, width] with a unit last stride")


def _validate_modulation(hidden: torch.Tensor, modulation: torch.Tensor) -> None:
    if (
        modulation.shape != (hidden.shape[0], 1, hidden.shape[2])
        or modulation.dtype != torch.float32
        or modulation.device != hidden.device
        or modulation.stride(-1) != 1
    ):
        raise ValueError("Wan modulation must be FP32 [batch, 1, width] on the same NPU with a unit last stride")

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Ascend 910_93 KDA ReplaySSM verify-record and correction-fold kernels."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from xllm_kernel import _npu_binding  # noqa: F401
from xllm_kernel.ops.attention.kda import (
    KDA_REPLAYSSM_CORRECTION_FOLD_CONTRACT,
    KDA_REPLAYSSM_VERIFY_RECORD_CONTRACT,
)
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

_prepare_fn = getattr(torch.ops.xllm_kernel, "prepare_ascendc_kda_replayssm", None)
_READY = bool(_prepare_fn()) if _prepare_fn is not None else False


def has_kda_replayssm() -> bool:
    """Return True when the AscendC KDA ReplaySSM OPP symbols are present."""
    return _READY


def _require_ready() -> None:
    if not _READY:
        raise RuntimeError("KDA ReplaySSM AscendC operators require an ascend910_93 xllm-kernel OPP build")


@register_kernel(
    name="npu.ascendc.kda_replayssm_verify_record",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Ascend 910_93 BF16 QKV/gate/beta [B*8, 8, 128] with FP32 state/records.",
    solution="ascendc",
    binding="aclnn",
    contract=KDA_REPLAYSSM_VERIFY_RECORD_CONTRACT,
)
def _verify_record(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    normalized_keys: torch.Tensor,
    corrections: torch.Tensor,
    decays: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _require_ready()
    return torch.ops.xllm_kernel.kda_replayssm_verify_record(
        query,
        key,
        value,
        gate,
        beta,
        state,
        a_log,
        dt_bias,
        state_indices,
        normalized_keys,
        corrections,
        decays,
        float(scale),
    )


@register_kernel(
    name="npu.ascendc.kda_replayssm_correction_fold",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Ascend 910_93 multi-layer FP32 SSM states and ReplaySSM correction records.",
    solution="ascendc",
    binding="aclnn",
    contract=KDA_REPLAYSSM_CORRECTION_FOLD_CONTRACT,
)
def _correction_fold(
    states: Sequence[torch.Tensor],
    normalized_keys: Sequence[torch.Tensor],
    corrections: Sequence[torch.Tensor],
    decays: Sequence[torch.Tensor],
    state_indices: torch.Tensor,
    accepted_lengths: torch.Tensor,
) -> None:
    _require_ready()
    torch.ops.xllm_kernel.kda_replayssm_correction_fold(
        list(states),
        list(normalized_keys),
        list(corrections),
        list(decays),
        state_indices,
        accepted_lengths,
    )

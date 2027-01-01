# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Device primitives for speculative sampling."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch

GREEDY_REJECTION_SAMPLE = Operation(
    OpContract("greedy_rejection_sample", 1, (), False, "greedy_rejection_sample"),
    (
        BackendModule(
            module="xllm_kernel.ops.speculative.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.greedy_rejection_sample",),
        ),
    ),
)
OPERATIONS = (GREEDY_REJECTION_SAMPLE,)


def greedy_rejection_sample(
    draft_token_ids: torch.Tensor, target_token_ids: torch.Tensor, bonus_token_ids: torch.Tensor
) -> torch.Tensor:
    """Return accepted target tokens through the first rejection, padded with -1."""
    return GREEDY_REJECTION_SAMPLE.get_prepared().function(draft_token_ids, target_token_ids, bonus_token_ids)

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind the DSA RoPE sparse attention ACLNN entry points."""

import torch

from xllm_kernel import _ascendc_opp  # noqa: F401
from xllm_kernel.ops.attention.dsa import SPARSE_FLASH_ATTENTION_LSE
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

torch.ops.xllm_kernel.prepare_ascendc_sparse_attention()

register_kernel(
    name=SPARSE_FLASH_ATTENTION_LSE.implementations[0],
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Sparse RoPE attention with optional softmax max and sum.",
    solution="ascendc",
    binding="aclnn",
    contract=SPARSE_FLASH_ATTENTION_LSE.contract,
)(torch.ops.xllm_kernel.sparse_flash_attention_lse.default)

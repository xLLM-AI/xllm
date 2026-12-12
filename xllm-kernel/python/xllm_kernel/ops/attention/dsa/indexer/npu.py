# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Bind the floating-point LightningIndexer CANN operator."""

import torch

from xllm_kernel import _npu_binding  # noqa: F401
from xllm_kernel.ops.attention.dsa.indexer import LIGHTNING_INDEXER
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

register_kernel(
    name="npu.aclnn.lightning_indexer",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Floating-point LightningIndexer with packed or batched queries and a paged key cache.",
    solution="aclnn",
    binding="aclnn",
    contract=LIGHTNING_INDEXER.contract,
)(torch.ops.xllm_kernel.lightning_indexer.default)

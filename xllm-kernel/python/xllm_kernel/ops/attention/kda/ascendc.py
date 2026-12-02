# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Prepare the package-owned KDA prefill, decode and verification bindings."""

import torch

from xllm_kernel import _ascendc_opp  # noqa: F401
from xllm_kernel.ops.attention.kda import CHUNK_KDA_FWD_CONTRACT, RECURRENT_KDA_CONTRACT
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

torch.ops.xllm_kernel.prepare_ascendc_kda()

for _contract in (CHUNK_KDA_FWD_CONTRACT, RECURRENT_KDA_CONTRACT):
    register_kernel(
        name=f"npu.ascendc.{_contract.operation}",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Chunk-64 BSND prefill or TND recurrent KDA with FP32 gates and state.",
        solution="ascendc",
        binding="aclnn",
        contract=_contract,
    )(getattr(torch.ops.xllm_kernel, _contract.operation).default)

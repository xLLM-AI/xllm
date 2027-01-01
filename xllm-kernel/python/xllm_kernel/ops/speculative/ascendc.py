# Copyright 2027 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bind the same AscendC verification kernel as the native sampler."""

from importlib.resources import files

import torch

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch_npu  # noqa: F401

    from xllm_kernel.ops.speculative import GREEDY_PREFIX_VERIFY

    _LIBRARY = files("xllm_kernel") / "ascendc_opp/xllm_kernel/lib/libgreedy_prefix_verify.so"
    torch.ops.load_library(str(_LIBRARY))
    register_kernel(
        name="npu.ascendc.greedy_prefix_verify",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Strided int32/int64 token tensors on one NPU.",
        solution="ascendc",
        binding="cpp",
        contract=GREEDY_PREFIX_VERIFY.contract,
    )(torch.ops.xllm_kernel.greedy_prefix_verify.default)

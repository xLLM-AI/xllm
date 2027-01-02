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

"""Bind the same AscendC greedy rejection sampling kernel as the native sampler."""

from importlib.resources import files

import torch
import torch_npu  # noqa: F401

from xllm_kernel.ops.speculative import GREEDY_REJECTION_SAMPLE
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel

_LIBRARY = files("xllm_kernel") / "ascendc_opp/xllm_kernel/lib/libgreedy_rejection_sample.so"
torch.ops.load_library(str(_LIBRARY))
register_kernel(
    name="npu.ascendc.greedy_rejection_sample",
    platform=PlatformEnum.NPU,
    execution_modes=("eager", "aclgraph"),
    input_domain="Strided int32/int64 token tensors on one NPU.",
    solution="ascendc",
    binding="cpp",
    contract=GREEDY_REJECTION_SAMPLE.contract,
)(torch.ops.xllm_kernel.greedy_rejection_sample.default)

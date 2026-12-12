# Copyright 2026 The xLLM Authors.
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

"""Initialize the shared native runtime before diffusion test collection."""

import os
from pathlib import Path

import torch

import xllm.python
from xllm import xllm_export  # noqa: F401
from xllm.python import _load_kernel_package
from xllm.python.platform import current_platform

# Exercise this checkout even when the runtime and an older diffusion wheel
# are installed in a separate environment.
xllm.python.__path__.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

if current_platform.is_npu() and torch.npu.is_available():
    # Initialize CANN before kernel registration loads TileLang's TVM.
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.npu.init()
    kernel_package = _load_kernel_package()
    from xllm_kernel.ops.collectives import has_matmul_reduce_scatter

    if has_matmul_reduce_scatter():
        # Direct collective tests bypass model construction, which prepares
        # the model's operation set during service startup.
        kernel_package.initialize(device="npu", execution_mode="eager", operations=("matmul_reduce_scatter",))

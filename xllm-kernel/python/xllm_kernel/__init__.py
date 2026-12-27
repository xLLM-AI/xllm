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

"""Python kernel contracts for xLLM; import does not load Torch or a device SDK."""

from collections.abc import Mapping
from functools import cache

from xllm_kernel.ops.normalization import prepare_rms_norm
from xllm_kernel.platform import CpuArchEnum, Platform, PlatformEnum, current_platform
from xllm_kernel.registry import PreparedKernel, register_kernel
from xllm_kernel.runtime import initialize
from xllm_kernel.selection import select_kernel

__version__ = "0.1.0"
__all__ = [
    "CpuArchEnum",
    "Platform",
    "PlatformEnum",
    "current_platform",
    "initialize",
    "initialize_model_ops",
    "prepare_rms_norm",
    "register_kernel",
    "select_kernel",
]


@cache
def initialize_model_ops() -> Mapping[str, PreparedKernel]:
    """Prepare the active device and export its model API once per worker.

    Native operators and the device must be ready before this call. Standalone
    callers requesting a subset use initialize() and the operator families.
    """
    from xllm_kernel._model_ops import cuda_model_operations, npu_model_operations

    if current_platform.is_cuda():
        prepared = initialize(device="cuda", operations=cuda_model_operations())
        from xllm_kernel import cuda as backend
    elif current_platform.is_npu():
        prepared = initialize(device="npu", operations=npu_model_operations())
        from xllm_kernel import npu as backend
    else:
        raise ImportError(f"no model operators for platform '{current_platform.device_type()}'")

    # Publish the backend's public functions only after all bindings succeed.
    exports = {name: getattr(backend, name) for name in backend.__all__}
    globals().update(exports)
    __all__.extend(exports)
    return prepared

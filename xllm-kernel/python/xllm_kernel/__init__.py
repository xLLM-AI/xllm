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
from types import ModuleType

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
    "bind_model_ops",
    "current_platform",
    "initialize",
    "initialize_model_ops",
    "prepare_rms_norm",
    "register_kernel",
    "select_kernel",
]


def bind_model_ops(backend: ModuleType) -> None:
    """Expose the active backend's public functions after device preparation."""
    exports = {name: getattr(backend, name) for name in backend.__all__}
    globals().update(exports)
    __all__.extend(exports)


@cache
def initialize_model_ops() -> Mapping[str, PreparedKernel]:
    """Prepare the NPU model API once per worker after native registration."""
    if not current_platform.is_npu():
        raise ImportError(f"no model operators for platform '{current_platform.device_type()}'")

    from xllm_kernel._model_ops import npu_model_operations

    prepared = initialize(device="npu", operations=npu_model_operations())
    from xllm_kernel import npu

    bind_model_ops(npu)
    return prepared

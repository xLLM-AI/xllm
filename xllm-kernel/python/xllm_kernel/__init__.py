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
from importlib import import_module
from types import ModuleType

from xllm_kernel.catalog import operation_groups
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
    "prepare_rms_norm",
    "register_kernel",
    "select_kernel",
]


def bind_model_ops(backend: ModuleType) -> None:
    """Expose the active backend's public functions after device preparation."""
    _publish({name: getattr(backend, name) for name in backend.__all__})


def _publish(exports: Mapping[str, object]) -> None:
    globals().update(exports)
    __all__.extend(exports)


def _bind_npu_ops(bindings: Mapping[str, PreparedKernel], requested: tuple[str, ...]) -> None:
    """Export the public API independently of device-specific availability."""
    exports: dict[str, object] = {name: plan.function for name, plan in bindings.items()}
    requested_names = set(requested)
    for group in operation_groups():
        names = tuple(op.contract.operation for op in group.OPERATIONS)
        if requested_names.isdisjoint(names):
            continue
        # Models can import a public wrapper before testing the device's
        # capabilities. Only a prepared implementation may actually run.
        for name in names:
            if name not in requested_names:
                continue
            api = getattr(group, name, None)
            if callable(api):
                exports[name] = api
        # Composite operators and weight preparation have no independent
        # selection policy. Load them only with the group that owns them.
        for path in getattr(group, "NPU_API_MODULES", ()):
            module = import_module(path)
            exports.update({name: getattr(module, name) for name in module.__all__})
        for name, api in getattr(group, "NPU_EXPORTS", {}).items():
            if name not in names or name in requested_names:
                exports[name] = api
    _publish(exports)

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

"""SDK-free operation and backend discovery metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from types import ModuleType

from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract, PreparedKernel


@dataclass(frozen=True)
class BackendModule:
    module: str
    platform: PlatformEnum
    requires: tuple[str, ...]
    implementations: tuple[str, ...] = ()

    @property
    def device(self) -> str:
        """Return the platform identifier for reports and CLI output."""
        return self.platform.value


@dataclass
class Operation:
    contract: OpContract
    backends: tuple[BackendModule, ...]
    include_by_default: bool = True
    prepared: PreparedKernel | None = field(default=None, init=False, repr=False)

    @property
    def implementations(self) -> tuple[str, ...]:
        """Expose CLI choices without importing device backends."""
        return tuple(name for backend in self.backends for name in backend.implementations)

    def get_prepared(self) -> PreparedKernel:
        """Return the startup binding without performing selection."""
        if self.prepared is None:
            raise RuntimeError("call xllm_kernel.initialize before using an operator")
        return self.prepared


_BUILTINS = (
    "xllm_kernel.ops.normalization",
    "xllm_kernel.ops.activation",
    "xllm_kernel.ops.gemm",
    "xllm_kernel.ops.quantization",
    "xllm_kernel.ops.hyper_connection",
    "xllm_kernel.ops.engram",
    "xllm_kernel.ops.kv_cache",
    "xllm_kernel.ops.moe",
    "xllm_kernel.ops.moe.mega",
    "xllm_kernel.ops.collectives",
    "xllm_kernel.ops.speculative",
    "xllm_kernel.ops.sampling",
    "xllm_kernel.ops.attention.dcp",
    "xllm_kernel.ops.attention.fia",
    "xllm_kernel.ops.attention.gdn",
    "xllm_kernel.ops.attention.gdn.mega",
    "xllm_kernel.ops.attention.kda",
    "xllm_kernel.ops.attention.laser",
    "xllm_kernel.ops.attention.mha",
    "xllm_kernel.ops.attention.mla",
    "xllm_kernel.ops.attention.msa",
    "xllm_kernel.ops.attention.rainfusion",
    "xllm_kernel.ops.attention.dsa.indexer",
    "xllm_kernel.ops.attention.dsv4",
    "xllm_kernel.ops.attention.dsv41",
    "xllm_kernel.ops.attention.dsa",
    "xllm_kernel.ops.positional_encoding",
)


def operation_groups() -> tuple[ModuleType, ...]:
    """Import public APIs and contracts without importing device backends."""
    return tuple(import_module(module) for module in _BUILTINS)


def load_operations() -> tuple[Operation, ...]:
    return tuple(operation for group in operation_groups() for operation in group.OPERATIONS)


def operation_exports(requested: tuple[str, ...]) -> dict[str, object]:
    """Collect public wrappers and helpers only for the requested families."""
    exports: dict[str, object] = {}
    wanted = set(requested)
    for group in operation_groups():
        names = tuple(op.contract.operation for op in group.OPERATIONS)
        if wanted.isdisjoint(names):
            continue
        # Wrappers remain importable even when a device lacks an implementation.
        # Load composite APIs only after device setup and only for this family.
        modules = group.public_modules() if hasattr(group, "public_modules") else ()
        for module in (group, *modules):
            public = getattr(module, "__all__", None)
            if public is None:
                public = (name for name in names if callable(getattr(module, name, None)))
            for name in public:
                if name in wanted or name not in names:
                    exports[name] = getattr(module, name)
    return exports

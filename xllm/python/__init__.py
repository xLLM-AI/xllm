# Copyright 2025-2026 The xLLM Authors.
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

"""Python-defined model graphs executed by xLLM's C++ worker.

Importing this package is intentionally runtime-neutral. The embedded C++
bootstrap calls :func:`initialize_runtime` after registering native operators
and before importing a Python model module. Models import their
operators directly from ``xllm_kernel``.

Keeping ordinary package import free of platform and native-operator side
effects lets build tools import leaf DSL modules such as
``xllm_kernel.ops.attention.gdn._tilelang`` before the xLLM binary exists.
"""

from __future__ import annotations

import importlib
import sys
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any


def _load_kernel_package() -> ModuleType:
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "setup.py").is_file() and (source_root / "CMakeLists.txt").is_file():
        kernel_path = str(source_root / "xllm-kernel" / "python")
        if kernel_path not in sys.path:
            sys.path.insert(0, kernel_path)
    return importlib.import_module("xllm_kernel")


@cache
def initialize_runtime() -> None:
    """Prepare the model operators after native registration and device setup."""
    xllm_kernel = _load_kernel_package()
    if xllm_kernel.current_platform.is_cuda():
        operations = ("partial_rotary_embedding",)
        if find_spec("triton") is not None:
            operations += ("write_fp8_kv", "quantize_query_fp8", "convert_xqa_pages")
        xllm_kernel.initialize(device="cuda", operations=operations)
        import xllm.python.kernels_cuda as cuda_backend

        xllm_kernel.bind_model_ops(cuda_backend)
        return

    from scripts.logger import logger

    if not xllm_kernel.current_platform.is_npu():
        raise ImportError(f"no model operators for platform '{xllm_kernel.current_platform.device_type()}'")
    prepared = xllm_kernel.initialize()
    for operation, kernel in prepared.items():
        logger.info("Python kernel %s: %s (generation=%s)", operation, kernel.spec.name, kernel.generation)


def __getattr__(name: str) -> Any:
    if name in {"get_model_class", "register_model"}:
        registry = importlib.import_module("xllm.python.registry")
        value = getattr(registry, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["get_model_class", "initialize_runtime", "register_model"]

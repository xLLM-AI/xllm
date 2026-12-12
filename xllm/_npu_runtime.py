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
# ==============================================================================

"""Configure the custom NPU operators shipped beside the server binary."""

from __future__ import annotations

import ctypes
import functools
import os
from pathlib import Path


def _prepend_env_paths(name: str, *paths: Path) -> None:
    search_paths = [str(path) for path in paths]
    existing = os.environ.get(name)
    if existing is not None:
        search_paths.extend(existing.split(os.pathsep))
    os.environ[name] = os.pathsep.join(dict.fromkeys(search_paths))


def configure_npu_runtime(binary_path: str) -> Path | None:
    """Select the operator bundle belonging to the binary about to be run.

    The source-tree launcher can select an installed binary or an explicit
    ``--binary-path``. Only inspect that binary's directory, so an unrelated
    launcher's bundled operators cannot override its runtime dependencies.
    Return the validated API library for callers loading an extension in the
    current process; changing LD_LIBRARY_PATH only affects future processes.
    """
    binary = Path(binary_path)
    opp_root = binary.resolve().parent / "opp"
    vendor_paths = []
    required_library = None
    if os.path.lexists(opp_root):
        vendor_root = opp_root / "vendors" / "custom_xllm_math"
        required_library = vendor_root / "op_api/lib/libcust_opapi.so"
        if not required_library.is_file():
            raise RuntimeError(f"Incomplete bundled xllm_ops: required library is missing: {required_library}")
        for name in ("op_impl", "op_proto"):
            required_dir = vendor_root / name
            if not required_dir.is_dir() or not any(required_dir.iterdir()):
                raise RuntimeError(
                    f"Incomplete bundled xllm_ops: required directory is missing or empty: {required_dir}"
                )
        vendor_paths.append(vendor_root)

    kernel_opp = binary.absolute().parent.parent / "xllm_kernel/ascendc_opp"
    for name in ("xllm_kernel", "xllm_kernel_math"):
        vendor = kernel_opp / name
        if vendor.is_dir():
            vendor_paths.append(vendor)

    if required_library is not None:
        _prepend_env_paths("LD_LIBRARY_PATH", required_library.parent)
    if vendor_paths:
        _prepend_env_paths("ASCEND_CUSTOM_OPP_PATH", *vendor_paths)
    return required_library


@functools.cache
def preload_npu_ops(library_path: Path) -> ctypes.CDLL:
    """Keep the bundled API loaded before resolving the extension's dependencies.

    glibc retains the library search path from process startup. An absolute
    dlopen selects this bundle before an older library on that search path;
    global visibility also makes its symbols available to operator plugins.
    Keep the handle alive for the lifetime of the process.
    """
    return ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)

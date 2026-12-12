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
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


def _prepend_env_path(name: str, path: Path) -> None:
    existing = os.environ.get(name)
    paths = [str(path)]
    if existing is not None:
        paths.extend(existing.split(os.pathsep))
    os.environ[name] = os.pathsep.join(dict.fromkeys(paths))


def _prepare_mindiesd() -> None:
    selection = os.environ.get("XLLM_KERNEL_OVERRIDE_LASER_ATTENTION")
    if selection in ("mindiesd", "npu.mindiesd.laser_attention") or (
        not selection and find_spec("mindiesd") is not None
    ):
        # CANN snapshots custom operator registrations during NPU initialization.
        # Import the SDK before loading an extension or starting native workers.
        import_module("mindiesd")


def _configure_kernel_operators(binary: Path) -> None:
    application = binary.absolute().parent
    kernel = application.parent / "xllm_kernel"
    runtime = Path(__file__).absolute().parent
    # A native host can find sibling wheels itself. Only use the launcher's
    # editable kernel for its own applications, never for an external binary.
    if not kernel.is_dir() and application in (runtime, runtime.with_name("xllm_diffusion")):
        spec = find_spec("xllm_kernel")
        if spec is None or spec.origin is None:
            return
        kernel = Path(spec.origin).parent
        triton = kernel / "triton_npu/binary"
        if triton.is_dir():
            os.environ.setdefault("TRITON_BINARY_PATH", str(triton))

    for name in ("xllm_kernel_math", "xllm_kernel"):
        vendor = kernel / "ascendc_opp" / name
        if vendor.is_dir():
            _prepend_env_path("ASCEND_CUSTOM_OPP_PATH", vendor)


def configure_npu_runtime(binary_path: str) -> Path | None:
    """Select the operator bundle belonging to the binary about to be run.

    Return the validated API library for callers loading an extension in the
    current process. Changing LD_LIBRARY_PATH only affects future processes.
    """
    binary = Path(binary_path)
    _configure_kernel_operators(binary)
    opp_root = binary.resolve().parent / "opp"
    if not os.path.lexists(opp_root):
        _prepare_mindiesd()
        return

    vendor_root = opp_root / "vendors" / "custom_xllm_math"
    library_dir = vendor_root / "op_api" / "lib"
    required_library = library_dir / "libcust_opapi.so"
    if not required_library.is_file():
        raise RuntimeError(f"Incomplete bundled xllm_ops: required library is missing: {required_library}")
    for name in ("op_impl", "op_proto"):
        required_dir = vendor_root / name
        if not required_dir.is_dir() or not any(required_dir.iterdir()):
            raise RuntimeError(f"Incomplete bundled xllm_ops: required directory is missing or empty: {required_dir}")

    _prepend_env_path("LD_LIBRARY_PATH", library_dir)
    _prepend_env_path("ASCEND_CUSTOM_OPP_PATH", vendor_root)
    _prepare_mindiesd()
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

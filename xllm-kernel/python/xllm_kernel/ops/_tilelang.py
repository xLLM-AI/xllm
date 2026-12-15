# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Ascend vector-core count for the TileLang launch adapters."""

import ctypes
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

import torch
from triton.runtime import driver

VECTOR_CORES = driver.active.utils.get_device_properties(device=torch.npu.current_device())["num_vectorcore"]
if VECTOR_CORES <= 0 or VECTOR_CORES % 2:
    raise RuntimeError(f"Invalid NPU vector-core count {VECTOR_CORES}")


def load_isolated_kernels(entrypoint: str, signatures: dict[str, list[type]], prefix: str) -> dict[str, Any]:
    # The embedded executable is not a Python interpreter. Use its build's Python.
    python = Path(sysconfig.get_path("scripts")) / f"python{sys.version_info.major}.{sys.version_info.minor}"
    package = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(package), env.get("PYTHONPATH"))))
    # TileLang and the CANN weight compiler can load incompatible TVM libraries.
    with tempfile.TemporaryDirectory(prefix=prefix) as directory:
        subprocess.run([str(python), "-m", entrypoint, directory, str(VECTOR_CORES)], env=env, check=True)
        functions = {}
        for name, arguments in signatures.items():
            call = ctypes.CDLL(str(Path(directory) / f"{name}.so")).call
            call.argtypes = [*arguments, ctypes.c_void_p]
            call.restype = None
            functions[name] = call
        return functions

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Compile launchers for fused addition and argmax."""

import fcntl
import shutil
import sys
from pathlib import Path

import tilelang
import torch_npu  # noqa: F401  # Register the NPU for TileLang cache deserialization.
from tilelang.cache import get_cache_dir

from xllm_kernel.ops.sampling._tilelang import add_argmax as kernel

if __name__ == "__main__":
    directory, cores = Path(sys.argv[1]), int(sys.argv[2])
    with (Path(get_cache_dir()) / "xllm-add-argmax.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, build in (
            ("partial", kernel.build_add_argmax_partial_kernel),
            ("finish", kernel.build_add_argmax_finish_kernel),
        ):
            compiled = tilelang.compile(build(cores), pass_configs=kernel.ADD_ARGMAX_PASS_CONFIGS)
            shutil.copyfile(compiled.adapter.lib._name, directory / f"{name}.so")

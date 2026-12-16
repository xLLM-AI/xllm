# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Compile launchers for the DSpark Markov greedy reduction."""

import fcntl
import shutil
import sys
from pathlib import Path

import tilelang
import torch_npu  # noqa: F401  # Register the NPU for TileLang cache deserialization.
from tilelang.cache import get_cache_dir

from xllm_kernel.ops.speculative._tilelang import dspark_markov_argmax as kernel


def compile_kernels(directory: Path, cores: int) -> None:
    with (Path(get_cache_dir()) / "xllm-dspark-markov.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, build in (
            ("partial", kernel.build_dspark_markov_argmax_partial_kernel),
            ("finish", kernel.build_dspark_markov_argmax_finish_kernel),
        ):
            compiled = tilelang.compile(build(cores), pass_configs=kernel.MARKOV_ARGMAX_PASS_CONFIGS)
            shutil.copyfile(compiled.adapter.lib._name, directory / f"{name}.so")


if __name__ == "__main__":
    compile_kernels(Path(sys.argv[1]), int(sys.argv[2]))

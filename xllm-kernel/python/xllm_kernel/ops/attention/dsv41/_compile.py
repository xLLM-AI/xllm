# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Compile the V4.1 programs outside the worker's CANN/TBE address space."""

import fcntl
import shutil
import sys
from pathlib import Path
from typing import Any

import tilelang
import torch_npu  # noqa: F401  # Registers the NPU device for TileLang disk-cache deserialization.
from tilelang.cache import get_cache_dir

from xllm_kernel.ops.attention.dsv41._tilelang import (
    v41_c2_pool_norm as c2,
)
from xllm_kernel.ops.attention.dsv41._tilelang import (
    v41_index_key_transform as key,
)
from xllm_kernel.ops.attention.dsv41._tilelang import (
    v41_index_query_quant as query,
)
from xllm_kernel.ops.attention.dsv41._tilelang import (
    v41_partial_rope as rope,
)


def _compile(directory: Path, cores: int) -> None:
    def emit(name: str, program: Any, configs: dict[str, bool]) -> None:
        kernel = tilelang.compile(program, pass_configs=configs)
        # The Ascend adapter loads a CDLL on both cache hits and misses.
        # Its transient compiler output path is unset on a disk-cache hit.
        shutil.copyfile(kernel.adapter.lib._name, directory / f"{name}.so")

    # TP/DP workers share TileLang's disk cache. Serialize cache publication.
    with (Path(get_cache_dir()) / "xllm-dsv41.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for dim in (128, 512):
            for heads in (1, 8):
                emit(f"rope_{dim}_{heads}", rope.build_v41_partial_rope_kernel(dim, heads, cores), rope.PASS_CONFIGS)
        emit(
            "swa",
            rope.build_v41_swa_rope_cache_kernel(512, cores),
            {
                **rope.PASS_CONFIGS,
                "tl.ascend_auto_cross_core_sync": False,
                "tl.ascend_auto_cv_combine": False,
            },
        )
        emit("key", key.build_index_key_transform_kernel(vec_core_num=cores), key.INDEX_TRANSFORM_PASS_CONFIGS)
        emit("query", query.build_index_query_quant_kernel(vec_core_num=cores), query.INDEX_QUERY_QUANT_PASS_CONFIGS)
        emit("c2", c2.build_c2_pool_norm_kernel(vec_core_num=cores), c2.C2_PASS_CONFIGS)
        emit("c2_decode", c2.build_c2_decode_pool_norm_kernel(vec_core_num=cores), c2.C2_PASS_CONFIGS)


if __name__ == "__main__":
    _compile(Path(sys.argv[1]), int(sys.argv[2]))

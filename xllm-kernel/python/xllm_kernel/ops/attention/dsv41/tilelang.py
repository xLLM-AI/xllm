# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Launch the prepared TileLang kernels on the caller's current NPU stream."""

import ctypes
import os
import subprocess
import sys
import sysconfig
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import torch

from xllm_kernel.ops.attention.dsv41 import TILELANG_OPERATIONS
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel


@cache
def prepare_v41_kernels() -> dict[str, Any]:
    from xllm_kernel.ops._tilelang import VECTOR_CORES

    # The binary embeds Python. sys.executable can point at the server itself.
    python = Path(sysconfig.get_path("scripts")) / f"python{sys.version_info.major}.{sys.version_info.minor}"
    package = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(package), env.get("PYTHONPATH"))))
    # TileLang and the CANN operator compiler used to load W8A8 weights
    # can load incompatible TVM libraries. Only load the JIT launchers here.
    with tempfile.TemporaryDirectory(prefix="xllm-dsv41-") as directory:
        subprocess.run(
            [str(python), "-m", "xllm_kernel.ops.attention.dsv41._compile", directory, str(VECTOR_CORES)],
            env=env,
            check=True,
        )
        ptr, integer, real = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
        signatures = {
            **{f"rope_{dim}_{heads}": [ptr] * 4 + [integer] * 3 for dim in (128, 512) for heads in (1, 8)},
            "swa": [ptr] * 6 + [integer, integer],
            "key": [ptr] * 4 + [integer, real],
            "query": [ptr] * 3 + [integer],
            "c2": [ptr] * 4 + [integer, real],
            "c2_decode": [ptr] * 7 + [integer, real],
        }
        functions = {}
        for name, arguments in signatures.items():
            call = ctypes.CDLL(str(Path(directory) / f"{name}.so")).call
            call.argtypes = [*arguments, ptr]
            call.restype = None
            functions[name] = call
        return functions


def _require_tensors(device: torch.device, dtype: torch.dtype, *values: torch.Tensor) -> None:
    if device.type != "npu" or any(t.device != device or t.dtype != dtype or not t.is_contiguous() for t in values):
        raise ValueError(f"expected contiguous {dtype} tensors on the same NPU, got inputs for {device}")


def _launch(name: str, tensors: tuple[torch.Tensor, ...], *scalars: int | float) -> None:
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    prepare_v41_kernels()[name](*(t.data_ptr() for t in tensors), *scalars, stream)


def _check_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offsets: torch.Tensor) -> None:
    _require_tensors(value.device, torch.bfloat16, value)
    _require_tensors(value.device, torch.float32, cos, sin)
    _require_tensors(value.device, torch.int32, offsets)
    if value.size(0) > 4096 or cos.shape != (value.size(0), 64) or sin.shape != cos.shape:
        raise ValueError("expected at most 4096 rows with 64 rotary coefficients per row")


def _partial_rope(
    value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offsets: torch.Tensor, inverse: bool
) -> None:
    if value.ndim not in (2, 3) or value.size(-1) not in (128, 512) or offsets.numel() != 512:
        raise ValueError("expected 128- or 512-wide RoPE heads and 512 swap offsets")
    heads = value.size(1) if value.ndim == 3 else 1
    if not 1 <= heads <= 128:
        raise ValueError("partial RoPE supports 1 to 128 heads")
    _check_rope(value, cos, sin, offsets)
    if value.size(0):
        tile = 1 if heads % 8 else 8
        _launch(f"rope_{value.size(-1)}_{tile}", (value, cos, sin, offsets), value.size(0), heads, int(inverse))


def _swa_rope_cache(
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    if value.ndim != 2 or value.size(1) != 512 or cache.ndim != 2 or cache.size(1) != 512:
        raise ValueError("SWA RoPE needs 512-wide KV rows")
    if not 0 < cache.size(0) <= 2**21 or slots.numel() != value.size(0) or offsets.numel() < 64:
        raise ValueError("invalid SWA cache capacity, slots or swap offsets")
    _check_rope(value, cos, sin, offsets)
    _require_tensors(value.device, torch.bfloat16, cache)
    _require_tensors(value.device, torch.int32, slots)
    if value.size(0):
        _launch("swa", (value, cos, sin, offsets, slots, cache), value.size(0), cache.size(0))


def _index_key(key: torch.Tensor, weight: torch.Tensor, cos_sin: torch.Tensor, eps: float) -> torch.Tensor:
    if key.ndim != 2 or key.size(1) != 128 or key.size(0) > 65536 or weight.numel() != 128:
        raise ValueError("index key transform requires up to 65536 rows of width 128")
    if cos_sin.shape != (key.size(0), 64):
        raise ValueError("expected 64 rotary coefficients per key")
    _require_tensors(key.device, torch.bfloat16, key, weight)
    _require_tensors(key.device, torch.float32, cos_sin)
    out = torch.empty_like(key)
    if key.size(0):
        _launch("key", (key, weight, cos_sin, out), key.size(0), eps)
    return out


def _index_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if query.ndim != 3 or not 0 < query.size(0) <= 4096 or query.size(1) not in (32, 64) or query.size(2) != 128:
        raise ValueError("index query quantization expects [1..4096, 32 or 64, 128]")
    _require_tensors(query.device, torch.bfloat16, query)
    codes = torch.empty_like(query, dtype=torch.int8)
    scales = query.new_empty(query.shape[:2], dtype=torch.float16)
    _launch("query", (query, codes, scales), scales.numel())
    return codes, scales


def _check_c2(kv: torch.Tensor, scores: torch.Tensor, weight: torch.Tensor) -> None:
    if kv.size(0) > 65536 or scores.shape != kv.shape or weight.numel() != 512:
        raise ValueError("invalid C2 row count, scores or normalization weight")
    _require_tensors(kv.device, torch.float32, kv, scores)
    _require_tensors(kv.device, torch.bfloat16, weight)


def _c2(kv: torch.Tensor, scores: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if kv.ndim != 3 or kv.shape[1:] != (2, 512):
        raise ValueError("C2 prefill requires pairs of 512-wide rows")
    _check_c2(kv, scores, weight)
    out = weight.new_empty((kv.size(0), 512))
    if kv.size(0):
        _launch("c2", (kv, scores, weight, out), kv.size(0), eps)
    return out


def _c2_decode(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state: torch.Tensor,
    state_scores: torch.Tensor,
    previous: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if kv.ndim != 2 or kv.size(1) != 512 or previous.shape != (kv.size(0),):
        raise ValueError("C2 decode requires 512-wide rows and one previous-row index per row")
    if state.ndim != 2 or state.size(1) != 512 or not 0 < state.size(0) <= 2**21 or state.shape != state_scores.shape:
        raise ValueError("invalid C2 decode state")
    _check_c2(kv, scores, weight)
    _require_tensors(kv.device, torch.float32, state, state_scores)
    _require_tensors(kv.device, torch.int32, previous)
    out = weight.new_empty(kv.shape)
    if kv.size(0):
        _launch("c2_decode", (kv, scores, state, state_scores, previous, weight, out), kv.size(0), eps)
    return out


for operation, implementation in zip(
    TILELANG_OPERATIONS, (_partial_rope, _swa_rope_cache, _index_key, _index_query, _c2, _c2_decode), strict=True
):
    register_kernel(
        name=operation.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain=operation.contract.operation,
        solution="tilelang",
        binding="python",
        contract=operation.contract,
    )(implementation)

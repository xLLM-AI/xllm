# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Launch fused addition and argmax on Ascend."""

from __future__ import annotations

import ctypes
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

# A part covers a contiguous vocabulary tile. The extra record lanes keep
# each partial writer on its own DMA cache line.
VOCAB_TILE = 4096
MAX_PARTS = 64
PARTIAL_RECORD_SIZE = 8


def prepare_add_argmax(logits: torch.Tensor) -> bool:
    import torch

    if (
        logits.dtype != torch.bfloat16
        or not 0 < logits.size(-1) <= MAX_PARTS * VOCAB_TILE
        or not torch.npu.get_device_name(logits.device).startswith("Ascend910_93")
    ):
        return False
    _launchers()
    return True


@cache
def _launchers() -> dict[str, Any]:
    from xllm_kernel.ops._tilelang import load_isolated_kernels

    ptr, integer = ctypes.c_void_p, ctypes.c_int32
    signatures: dict[str, list[type]] = {
        "partial": [ptr] * 3 + [integer] * 4,
        "finish": [ptr] * 3 + [integer] * 3,
    }
    return load_isolated_kernels(
        "xllm_kernel.ops.sampling._tilelang._compile_add_argmax", signatures, "xllm-add-argmax-"
    )


def add_argmax(
    logits: torch.Tensor, previous: torch.Tensor, bias: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    import torch

    if logits.dtype != torch.bfloat16 or logits.stride(-1) != 1:
        raise ValueError("Fused sampling requires BF16 logits with unit vocabulary stride")
    rows, steps, vocab = logits.shape
    parts = (vocab + VOCAB_TILE - 1) // VOCAB_TILE
    if not 0 < parts <= MAX_PARTS:
        raise ValueError(f"add_argmax requires a vocabulary size between 1 and {MAX_PARTS * VOCAB_TILE}")
    workspace = logits.new_empty((rows, parts, PARTIAL_RECORD_SIZE), dtype=torch.float32)
    tokens = logits.new_empty((rows, steps), dtype=torch.int64)
    next_ids = tokens.new_empty((rows,))
    stream = torch.npu.current_stream(logits.device).npu_stream
    launchers = _launchers()
    partial, finish = launchers["partial"], launchers["finish"]
    scratch, ids = workspace.data_ptr(), next_ids.data_ptr()
    for step, base in enumerate(logits.unbind(1)):
        offset = bias(previous)
        if offset.shape != base.shape or offset.dtype != torch.bfloat16 or offset.stride(-1) != 1:
            raise ValueError("Fused sampling requires a contiguous BF16 bias vector per logit row")
        partial(base.data_ptr(), offset.data_ptr(), scratch, rows, vocab, base.stride(0), offset.stride(0), stream)
        finish(scratch, ids, tokens[:, step].data_ptr(), rows, parts, steps, stream)
        del offset
        previous = next_ids
    return tokens

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Launch the fixed-greedy DSpark Markov reduction on Ascend."""

from __future__ import annotations

import ctypes
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

# A part covers a contiguous vocabulary tile. The extra record lanes keep
# each partial writer on its own DMA cache line.
VOCAB_TILE = 4096
MAX_PARTS = 64
PARTIAL_RECORD_SIZE = 8


@cache
def prepare_greedy_markov_argmax() -> dict[str, Any]:
    from xllm_kernel.ops._tilelang import load_isolated_kernels

    ptr, integer = ctypes.c_void_p, ctypes.c_int32
    signatures = {
        "partial": [ptr] * 3 + [integer] * 4,
        "finish": [ptr] * 3 + [integer] * 3,
    }
    return load_isolated_kernels(
        "xllm_kernel.ops.speculative._tilelang._compile_markov", signatures, "xllm-dspark-markov-"
    )


def greedy_markov_argmax(
    base: torch.Tensor, bias: torch.Tensor, workspace: torch.Tensor, proposal: torch.Tensor
) -> torch.Tensor:
    import torch

    rows, vocab = base.shape
    parts = workspace.size(1)
    tokens = base.new_empty((rows,), dtype=torch.int64)
    stream = torch.npu.current_stream(base.device).npu_stream
    launchers = prepare_greedy_markov_argmax()
    launchers["partial"](
        base.data_ptr(), bias.data_ptr(), workspace.data_ptr(), rows, vocab, base.stride(0), bias.stride(0), stream
    )
    launchers["finish"](
        workspace.data_ptr(), tokens.data_ptr(), proposal.data_ptr(), rows, parts, proposal.stride(0), stream
    )
    return tokens

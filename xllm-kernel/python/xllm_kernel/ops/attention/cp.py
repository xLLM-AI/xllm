# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Host-side zigzag context-parallel index construction."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from operator import index
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def build_cp_context(
    q_cu_seq_lens: Sequence[int],
    kv_seq_lens: Sequence[int] | None,
    cp_size: int,
    cp_rank: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
    torch.Tensor,
    list[int],
    bool,
]:
    cp_size = index(cp_size)
    cp_rank = index(cp_rank)
    if cp_size <= 1:
        raise ValueError("CP context cp_size must be greater than 1")
    if not 0 <= cp_rank < cp_size:
        raise ValueError(f"CP context cp_rank must be in [0, {cp_size}), got {cp_rank}")
    if kv_seq_lens is not None and len(q_cu_seq_lens) != len(kv_seq_lens) + 1:
        raise ValueError("CP query and KV lengths must describe the same number of requests")

    query_lengths = [index(end) - index(start) for start, end in pairwise(q_cu_seq_lens)]
    kv_lengths = query_lengths if kv_seq_lens is None else [index(length) for length in kv_seq_lens]
    for request_id, (query_length, kv_length) in enumerate(zip(query_lengths, kv_lengths, strict=True)):
        if query_length < 0:
            raise ValueError(f"CP request {request_id}: query length must be nonnegative")
        if kv_length < query_length:
            raise ValueError(f"CP request {request_id}: KV length must be at least the query length")

    import torch

    from xllm_kernel import _npu_binding  # noqa: F401

    indices = torch.ops.xllm_kernel.build_cp_context(query_lengths, kv_lengths, cp_size, cp_rank, device)
    return (*indices, kv_lengths != query_lengths)

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Per-forward visibility masks and graph workspace ownership for FIA."""

from __future__ import annotations

import torch
from xllm_kernel.ops.attention.fia.mask import build_visibility_mask

from xllm.python.model_executor.forward_context import (
    borrow_acl_graph_tensor,
    get_execution_workspace,
    shares_execution_workspace,
)


class FiaVisibility:
    def __init__(self) -> None:
        self._live: dict[tuple[object, ...], torch.Tensor] = {}

    def reset(self) -> None:
        self._live.clear()

    def options(
        self,
        query: torch.Tensor,
        kv_lengths: torch.Tensor,
        key_positions_or_capacity: torch.Tensor | int,
        *,
        causal: bool = False,
        sliding_window: int = 0,
        borrow: bool = False,
    ) -> dict[str, torch.Tensor]:
        query_width = query.shape[2] if query.ndim == 4 else query.shape[0] // kv_lengths.numel()
        decode_workspace = causal and not sliding_window
        shared_workspace = decode_workspace and shares_execution_workspace()
        explicit_positions = isinstance(key_positions_or_capacity, torch.Tensor)
        kv_capacity = key_positions_or_capacity.shape[-1] if explicit_positions else key_positions_or_capacity
        cache_key = (query_width, kv_capacity, causal, sliding_window, explicit_positions)
        mask = self._live.get(cache_key) if not decode_workspace or shared_workspace else None
        if mask is None:
            out = None
            if shared_workspace:
                shape = (kv_lengths.numel(), 1, query_width, kv_capacity)
                out = get_execution_workspace(
                    ("DEVICE_LENGTH_DECODE_MASK", *shape),
                    lambda: torch.empty(
                        kv_lengths.numel() * query_width * kv_capacity, dtype=torch.bool, device=kv_lengths.device
                    ),
                ).view(shape)
            mask = build_visibility_mask(
                kv_lengths,
                key_positions_or_capacity,
                query_width,
                causal=causal,
                sliding_window=sliding_window,
                out=out,
            )
            if not decode_workspace or shared_workspace:
                self._live[cache_key] = mask
        return {"atten_mask": borrow_acl_graph_tensor(mask) if borrow else mask}

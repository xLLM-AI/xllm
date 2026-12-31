# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Paged FIA with device-resident KV lengths."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import torch

from xllm_kernel.ops.attention.fia.mask import paged_attention_mask

_Result = TypeVar("_Result")


class PagedFIA:
    """Share visibility across the layers of one forward, before FIA task capture."""

    def __init__(self) -> None:
        self._masks: dict[tuple[object, ...], torch.Tensor] = {}
        self._windows: dict[tuple[torch.Tensor, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(
        self,
        operator: Callable[..., _Result],
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        block_table: torch.Tensor,
        device_kv_lengths: torch.Tensor,
        kv_seq_lens: list[int] | None = None,
        causal: bool = False,
        sliding_window: int = 0,
        get_workspace: Callable[[tuple[object, ...], Callable[[], torch.Tensor]], torch.Tensor] | None = None,
        borrow: Callable[[torch.Tensor], torch.Tensor] | None = None,
        **options: object,
    ) -> _Result:
        page_size = key.shape[1]
        width = query.shape[2] if query.ndim == 4 else query.shape[0] // device_kv_lengths.numel()
        positions = None
        if sliding_window > 0:
            block_table, positions = self._window(block_table, device_kv_lengths, width, page_size, sliding_window)
        capacity = block_table.shape[1] * page_size
        if kv_seq_lens is None:
            kv_seq_lens = [capacity] * block_table.shape[0]
        mask = paged_attention_mask(
            width,
            device_kv_lengths,
            positions if positions is not None else capacity,
            cache=self._masks,
            causal=causal,
            sliding_window=sliding_window,
            workspace=get_workspace,
        )
        # The explicit mask already encodes causality and the window. Forwarding
        # those flags would also enable the vendor's compressed sparse mode.
        return operator(
            query,
            key,
            value,
            block_table=block_table,
            kv_seq_lens=kv_seq_lens,
            atten_mask=borrow(mask) if borrow is not None else mask,
            **options,
        )

    def _window(
        self, source: torch.Tensor, lengths: torch.Tensor, width: int, page_size: int, sliding_window: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Layers can share logical positions but read different physical pages.
        cache_key = (source, width, page_size, sliding_window)
        window = self._windows.get(cache_key)
        if window is None:
            window_tokens = sliding_window + width - 1
            pages = min((window_tokens + 2 * (page_size - 1)) // page_size, source.shape[1])
            first_page = (lengths - window_tokens).clamp_min(0) // page_size
            columns = first_page[:, None] + torch.arange(pages, device=source.device, dtype=first_page.dtype)
            valid = (columns * page_size < lengths[:, None]) & (columns < source.shape[1])
            indices = columns.clamp_max(source.shape[1] - 1).to(torch.int64)
            block_table = torch.where(valid, source.gather(1, indices), source[:, :1]).contiguous()
            positions = first_page.view(-1, 1, 1, 1) * page_size + torch.arange(
                pages * page_size, device=source.device, dtype=lengths.dtype
            ).view(1, 1, 1, -1)
            window = block_table, positions
            self._windows[cache_key] = window
        return window

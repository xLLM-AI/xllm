# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NPU paged-attention support kernels.

Both operators are capturable: they read only their arguments, so a decode
graph can replay them without re-planning.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from xllm_kernel.ops.attention.fia import get_fused_attention
from xllm_kernel.ops.kv_cache import update_decode_graph_metadata

from xllm.python.model_executor.forward_context import (
    borrow_acl_graph_tensor,
    get_execution_workspace,
    shares_execution_workspace,
)

_MIN_PAD_HEAD_DIM = 64
_MAX_PAD_HEAD_DIM = 128


class FiaVisibility:
    def __init__(self) -> None:
        self._live: dict[tuple[object, ...], torch.Tensor] = {}
        self._windowed: dict[int | None, tuple[torch.Tensor, torch.Tensor]] = {}

    def reset(self) -> None:
        self._live.clear()
        self._windowed.clear()

    def bind(
        self,
        operator: Callable[..., tuple[torch.Tensor, torch.Tensor]],
        query: torch.Tensor,
        kv_lengths: torch.Tensor,
        kv_capacity: int | torch.Tensor,
        *,
        causal: bool = False,
        sliding_window: int = 0,
        decode_workspace: bool = False,
        borrow: bool = False,
        **options: object,
    ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        query_width = query.shape[-2] if query.ndim == 4 else query.shape[0] // kv_lengths.numel()
        shared_workspace = decode_workspace and shares_execution_workspace()
        if isinstance(kv_capacity, int):
            key_positions = None
        else:
            key_positions, kv_capacity = kv_capacity, kv_capacity.shape[-1]
        cache_key = (query_width, kv_capacity, causal, sliding_window, key_positions is not None, decode_workspace)
        mask = self._live.get(cache_key) if not decode_workspace or shared_workspace else None
        if mask is None:
            lengths = kv_lengths.view(-1, 1, 1, 1)
            if key_positions is None:
                dtype = torch.int32 if decode_workspace else torch.int64
                key_positions = torch.arange(kv_capacity, dtype=dtype, device=lengths.device).view(1, 1, 1, -1)
            if shared_workspace:
                shape = (lengths.shape[0], 1, query_width, kv_capacity)
                mask = get_execution_workspace(
                    ("DEVICE_LENGTH_DECODE_MASK", *shape),
                    lambda: torch.empty(
                        lengths.numel() * query_width * kv_capacity, dtype=torch.bool, device=lengths.device
                    ),
                ).view(shape)
                if causal and query_width > 1:
                    offsets = torch.arange(query_width, dtype=lengths.dtype, device=lengths.device)
                    query_positions = lengths - query_width + offsets.view(1, 1, -1, 1)
                    torch.gt(key_positions, query_positions, out=mask)
                else:
                    torch.ge(key_positions, lengths, out=mask)
            else:
                if sliding_window > 0 or (causal and query_width > 1):
                    rows = torch.arange(query_width, device=lengths.device).view(1, 1, -1, 1)
                    query_positions = lengths - query_width + rows
                    mask = key_positions > query_positions if causal else key_positions >= lengths
                    if sliding_window > 0:
                        mask = mask | (key_positions <= query_positions - sliding_window)
                else:
                    mask = key_positions >= lengths
                mask = mask.expand(-1, 1, query_width, -1).contiguous()
            if not decode_workspace or shared_workspace:
                self._live[cache_key] = mask
        return partial(operator, atten_mask=borrow_acl_graph_tensor(mask) if borrow else mask, **options)

    def windowed(
        self,
        operator: Callable[..., tuple[torch.Tensor, torch.Tensor]],
        query: torch.Tensor,
        block_table: torch.Tensor,
        kv_lengths: torch.Tensor,
        key_cache: torch.Tensor,
        *,
        causal: bool,
        sliding_window: int,
        layer_id: int | None,
        translate: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        table = self._windowed.get(layer_id)
        if table is None:
            page_size = key_cache.size(1)
            window_tokens = sliding_window + query.shape[2] - 1
            pages = min((window_tokens + 2 * (page_size - 1)) // page_size, block_table.shape[1])
            first_page = (kv_lengths - window_tokens).clamp_min(0) // page_size
            columns = first_page[:, None] + torch.arange(pages, device=block_table.device, dtype=first_page.dtype)
            valid = (columns * page_size < kv_lengths[:, None]) & (columns < block_table.shape[1])
            indices = columns.clamp_max(block_table.shape[1] - 1).to(torch.int64)
            block_table = torch.where(valid, block_table.gather(1, indices), block_table[:, :1]).contiguous()
            if translate is not None:
                block_table = translate(block_table)
            key_positions = first_page.view(-1, 1, 1, 1) * page_size + torch.arange(
                pages * page_size, device=block_table.device, dtype=kv_lengths.dtype
            ).view(1, 1, 1, -1)
            table = block_table, key_positions
            self._windowed[layer_id] = table
        block_table, key_positions = table
        return self.bind(
            operator,
            query,
            kv_lengths,
            key_positions,
            causal=causal,
            sliding_window=sliding_window,
            block_table=block_table,
            actual_seq_lengths_kv=[key_positions.shape[-1]] * query.shape[0],
        )

    @staticmethod
    def workspace(
        operator: Callable[..., torch.Tensor],
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        actual_seq_lengths_kv: list[int],
        **options: object,
    ) -> torch.Tensor:
        return operator(
            query=query,
            key=key,
            value=value,
            atten_mask=torch.empty(
                (query.shape[0], 1, query.shape[2], actual_seq_lengths_kv[0]), dtype=torch.bool, device=query.device
            ),
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            **options,
        )


def vision_fusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_ends: list[int],
) -> torch.Tensor:
    head_dim = q.shape[-1]
    padded = _MIN_PAD_HEAD_DIM < head_dim < _MAX_PAD_HEAD_DIM
    if padded:
        q, k, v = (F.pad(tensor, (0, _MAX_PAD_HEAD_DIM - head_dim)) for tensor in (q, k, v))
    output, _ = get_fused_attention().run(
        query=q.contiguous(),
        key=k.contiguous(),
        value=v.contiguous(),
        actual_seq_lengths=seq_ends,
        **({"scale": head_dim**-0.5} if padded else {}),
    )
    return output[..., :head_dim]


__all__ = [
    "update_decode_graph_metadata",
    "vision_fusion_attention",
]

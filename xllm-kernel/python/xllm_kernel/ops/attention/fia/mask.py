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

"""Device-side visibility masks and variable-length vision attention."""

from __future__ import annotations

from collections.abc import Callable
from math import prod

import torch
import torch.nn.functional as F

from xllm_kernel.ops.attention.fia import get_fused_attention

_MIN_PAD_HEAD_DIM = 64
_MAX_PAD_HEAD_DIM = 128
_FIA_BLOCK_SIZE = 128


def paged_attention_mask(
    query_width: int,
    kv_lengths: torch.Tensor,
    key_positions_or_capacity: torch.Tensor | int,
    *,
    cache: dict[tuple[object, ...], torch.Tensor],
    causal: bool = False,
    sliding_window: int = 0,
    workspace: Callable[[tuple[object, ...], Callable[[], torch.Tensor]], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Reuse masks across layers of one forward, before FIA task capture.

    Layers of a forward share the same lengths and logical key positions,
    even when each layer uses a different physical block table.
    """
    explicit_positions = isinstance(key_positions_or_capacity, torch.Tensor)
    capacity = key_positions_or_capacity.shape[-1] if explicit_positions else key_positions_or_capacity
    key = (query_width, capacity, causal, sliding_window, explicit_positions)

    # Causal decode can reuse a mask only when graph replay is serialized.
    decode = causal and not sliding_window
    reuse = not decode or workspace is not None
    mask = cache.get(key) if reuse else None
    if mask is not None:
        return mask

    out = None
    if decode and workspace is not None:
        shape = (kv_lengths.numel(), 1, query_width, capacity)
        out = workspace(
            ("DEVICE_LENGTH_DECODE_MASK", *shape),
            lambda: torch.empty(prod(shape), dtype=torch.bool, device=kv_lengths.device),
        ).view(shape)
    mask = _build_visibility_mask(
        kv_lengths,
        key_positions_or_capacity,
        query_width,
        causal=causal,
        sliding_window=sliding_window,
        out=out,
    )
    if reuse:
        cache[key] = mask
    return mask


def _build_visibility_mask(
    kv_lengths: torch.Tensor,
    key_positions_or_capacity: torch.Tensor | int,
    query_width: int,
    *,
    causal: bool,
    sliding_window: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a boolean FIA mask. Only causal decode without a window supplies an output buffer."""
    lengths = kv_lengths.view(-1, 1, 1, 1)
    if isinstance(key_positions_or_capacity, int):
        dtype = torch.int32 if causal and not sliding_window else torch.int64
        key_positions = torch.arange(key_positions_or_capacity, dtype=dtype, device=lengths.device).view(1, 1, 1, -1)
    else:
        key_positions = key_positions_or_capacity
    if out is not None:
        if query_width == 1:
            return torch.ge(key_positions, lengths, out=out)
        offsets = torch.arange(query_width, dtype=lengths.dtype, device=lengths.device)
        query_positions = lengths - query_width + offsets.view(1, 1, -1, 1)
        return torch.gt(key_positions, query_positions, out=out)

    if sliding_window > 0 or (causal and query_width > 1):
        rows = torch.arange(query_width, device=lengths.device).view(1, 1, -1, 1)
        query_positions = lengths - query_width + rows
        mask = key_positions > query_positions if causal else key_positions >= lengths
        if sliding_window > 0:
            mask = mask | (key_positions <= query_positions - sliding_window)
    else:
        mask = key_positions >= lengths
    return mask.expand(-1, 1, query_width, -1).contiguous()


def vision_fusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_cu_seq_lens: list[int],
) -> torch.Tensor:
    head_dim = q.shape[-1]
    if _MIN_PAD_HEAD_DIM < head_dim < _MAX_PAD_HEAD_DIM:
        q, k, v = (F.pad(tensor, (0, _MAX_PAD_HEAD_DIM - head_dim)) for tensor in (q, k, v))
    output, _ = get_fused_attention()(
        query=q.contiguous(),
        key=k.contiguous(),
        value=v.contiguous(),
        block_size=_FIA_BLOCK_SIZE,
        q_cu_seq_lens=q_cu_seq_lens,
        scale=head_dim**-0.5,
    )
    return output[..., :head_dim]


# Full bidirectional window (INT32_MAX), matching C++ kSwaIntMax.
_FULL_ATTENTION_WINDOW = 2147483647


def packed_infer_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    actual_seq_lengths: list[int],
    num_heads: int,
    num_key_value_heads: int,
    scale: float,
    input_layout: str = "TND",
) -> torch.Tensor:
    """Run bidirectional packed self-attention using fused infer attention.

    Cumulative sequence lengths keep media items independent. This uses the
    infer-attention operator, distinct from ``vision_fusion_attention``.
    """
    import torch_npu

    # No mask or paged KV: sparse_mode=0 selects dense attention, and the
    # full window states the bidirectional contract explicitly.
    return torch_npu.npu_fused_infer_attention_score(
        query=query,
        key=key.contiguous(),
        value=value.contiguous(),
        actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        scale=scale,
        input_layout=input_layout,
        sparse_mode=0,
        pre_tokens=_FULL_ATTENTION_WINDOW,
        next_tokens=_FULL_ATTENTION_WINDOW,
    )[0]


__all__ = [
    "packed_infer_attention",
    "vision_fusion_attention",
]

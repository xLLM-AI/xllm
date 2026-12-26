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

import torch
import torch.nn.functional as F

from xllm_kernel.ops.attention.fia import get_fused_attention

_MIN_PAD_HEAD_DIM = 64
_MAX_PAD_HEAD_DIM = 128
_FIA_BLOCK_SIZE = 128


def build_visibility_mask(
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

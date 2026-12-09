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
_FIA_BLOCK_SIZE = 128


class FiaVisibility:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._compressed: torch.Tensor | None = None
        self._live: dict[tuple[object, ...], torch.Tensor] = {}

    def reset(self) -> None:
        self._live.clear()

    def packed(self, *, causal: bool, sliding_window: int = 0) -> dict[str, object]:
        options: dict[str, object] = {"causal": causal}
        if sliding_window > 0:
            options["sliding_window"] = sliding_window
        if causal or sliding_window > 0:
            if self._compressed is None:
                self._compressed = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), 1).to(self.device)
            options["atten_mask"] = self._compressed
        return options

    def live(
        self,
        query: torch.Tensor,
        kv_lengths: torch.Tensor,
        key_positions_or_capacity: torch.Tensor | int,
        *,
        causal: bool = False,
        sliding_window: int = 0,
        decode_workspace: bool = False,
        borrow: bool = False,
    ) -> dict[str, object]:
        query_width = query.shape[2] if query.ndim == 4 else query.shape[0] // kv_lengths.numel()
        shared_workspace = decode_workspace and shares_execution_workspace()
        if isinstance(key_positions_or_capacity, int):
            key_positions, kv_capacity = None, key_positions_or_capacity
        else:
            key_positions, kv_capacity = key_positions_or_capacity, key_positions_or_capacity.shape[-1]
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
        return {"atten_mask": borrow_acl_graph_tensor(mask) if borrow else mask}

    @staticmethod
    def workspace(query: torch.Tensor, kv_capacity: int) -> dict[str, object]:
        return {
            "atten_mask": torch.empty(
                (query.shape[0], 1, query.shape[2], kv_capacity), dtype=torch.bool, device=query.device
            ),
        }


def vision_fusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    actual_seq_qlen: list[int],
    actual_seq_kvlen: list[int],
    num_heads: int,
    scale: float,
    input_layout: str = "TND",
) -> torch.Tensor:
    """Run TND vision attention through Fused Infer Attention.

    Args:
        q, k, v: Query/key/value in the layout specified by ``input_layout``.
        actual_seq_qlen: Cumulative query sequence lengths.
        actual_seq_kvlen: Cumulative key/value sequence lengths.
        num_heads: Number of attention heads.
        scale: Attention scaling factor.
        input_layout: Tensor layout (default ``"TND"``).

    Returns:
        Attention output with same shape as ``q``.
    """
    import torch_npu

    if input_layout == "TND":
        # Match vLLM-Ascend's MM encoder FIA path. Padding changes storage,
        # while scale continues to describe the original head dimension.
        head_dim = q.shape[-1]
        if _MIN_PAD_HEAD_DIM < head_dim < _MAX_PAD_HEAD_DIM:
            q, k, v = (F.pad(tensor, (0, _MAX_PAD_HEAD_DIM - head_dim)) for tensor in (q, k, v))
        output, _ = get_fused_attention()(
            query=q.contiguous(),
            key=k.contiguous(),
            value=v.contiguous(),
            block_table=None,
            input_layout="TND",
            block_size=_FIA_BLOCK_SIZE,
            actual_seq_lengths=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_kvlen,
            num_key_value_heads=k.shape[1],
            num_heads=num_heads,
            scale=scale,
        )
        return output[..., :head_dim]

    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_kvlen=actual_seq_kvlen,
        head_num=num_heads,
        scale=scale,
        input_layout=input_layout,
    )[0]


__all__ = [
    "update_decode_graph_metadata",
    "vision_fusion_attention",
]

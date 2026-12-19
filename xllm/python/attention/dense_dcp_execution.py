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

"""Dense DCP operator execution and entry-owned ACL graph resources."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from xllm_kernel.ops.attention.fia import get_fused_attention

from xllm.python.attention.backend import AttentionMetadata, LayerCache, normalize_attention_lse
from xllm.python.attention.dense_dcp_metadata import DenseDcpMetadata
from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
    fused_dcp_lse_combine,
    pack_dcp_output_lse,
    packed_send_shape,
)
from xllm.python.model_executor.forward_context import (
    get_execution_buffer,
    get_execution_context,
    get_execution_workspace,
    get_forward_context,
)


@dataclass(frozen=True, slots=True)
class _FiaBuffers:
    workspace: torch.Tensor
    output: torch.Tensor
    lse: torch.Tensor
    block_table: torch.Tensor


class DenseDcpFia:
    """Run paged FIA without exposing capture/task-update details to attention.

    Only prepare() selects the current entry's buffers. Each captured task binds
    its own entry metadata, buffers and layer Q/K/V; it never reads that mutable
    selection again. Host list changes take effect via FIA task update, not by
    merely mutating Python objects after capture.
    """

    def __init__(self, num_heads: int, scale: float, dtype: torch.dtype) -> None:
        self._num_heads = num_heads
        self._scale = scale
        self._dtype = dtype
        self._fia = get_fused_attention()
        self._cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._buffers: _FiaBuffers | None = None

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        for cache in layer_caches:
            if (key := cache.key) is None:
                continue
            if (value := cache.value) is None or key.ndim != 4 or value.ndim != 4:
                break
            self._cache = key, value
            return
        raise RuntimeError("Dense DCP FIA requires four-dimensional paged key and value caches")

    def prepare(self, metadata: AttentionMetadata, *, graph_mode: bool) -> None:
        if not graph_mode:
            self._buffers = None
            return
        dcp_metadata = get_execution_context(DenseDcpMetadata)
        if dcp_metadata is None:
            raise RuntimeError("Dense DCP FIA requires builder metadata before graph preparation")
        table = metadata.block_table
        if table is None or table.dtype != torch.int32:
            raise RuntimeError("Dense DCP graph FIA requires the runner's persistent int32 block table")
        if dcp_metadata.block_table is not None and dcp_metadata.block_table.data_ptr() != table.data_ptr():
            raise RuntimeError("Dense DCP graph block-table address changed after preparation")
        if table.shape[0] + 1 != len(dcp_metadata.q_cu_seq_lens):
            raise RuntimeError("Dense DCP graph block-table rows must match the decode capacity")
        if self._cache is None:
            raise RuntimeError("Dense DCP FIA requires bound layer caches")
        key_cache, value_cache = self._cache
        num_tokens = dcp_metadata.q_cu_seq_lens[-1]
        head_dim = key_cache.shape[-1]
        key = (num_tokens, self._num_heads, head_dim, *key_cache.shape[:2], table.shape[1], str(self._dtype))
        output = get_execution_buffer(
            ("DENSE_DCP_FIA_OUTPUT", *key),
            lambda: torch.empty((num_tokens, self._num_heads, head_dim), dtype=self._dtype, device=key_cache.device),
        )
        lse = get_execution_buffer(
            ("DENSE_DCP_FIA_LSE", *key),
            lambda: torch.empty((num_tokens, self._num_heads, 1), dtype=torch.float32, device=key_cache.device),
        )
        # The workspace query only needs tensor descriptors. Reuse the output
        # and actual caches instead of allocating dummy Q/KV on every prepare.
        workspace = get_execution_workspace(
            ("DENSE_DCP_FIA_WORKSPACE", *key),
            lambda: self._fia.workspace(
                output, key_cache, value_cache, block_table=table, **self._kwargs(dcp_metadata)
            ),
        )
        dcp_metadata.block_table = table
        self._buffers = _FiaBuffers(workspace, output, lse, table)

    def _kwargs(self, metadata: DenseDcpMetadata) -> dict[str, object]:
        return {
            "q_cu_seq_lens": metadata.q_cu_seq_lens,
            "actual_seq_lengths_kv": metadata.local_kv_lengths,
            "scale": self._scale,
            "softmax_lse_flag": True,
        }

    def run(
        self, query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, metadata: DenseDcpMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        graph_context = get_forward_context().acl_graph
        if graph_context is None:
            if metadata.block_table is None:
                raise RuntimeError("Dense DCP cached FIA requires a block table")
            return self._fia.run(
                query, key_cache, value_cache, block_table=metadata.block_table, **self._kwargs(metadata)
            )

        buffers = self._buffers
        if buffers is None or buffers.block_table is not metadata.block_table:
            raise RuntimeError("Dense DCP graph FIA resources are not prepared for this entry")

        graph_context.capture_task(
            self._fia.out,
            query,
            key_cache,
            value_cache,
            block_table=buffers.block_table,
            **self._kwargs(metadata),
            workspace=buffers.workspace,
            out=[buffers.output, buffers.lse],
        )
        return buffers.output, buffers.lse


def merge_dcp_context(
    context_output: torch.Tensor,
    context_lse: torch.Tensor,
    dcp_metadata: DenseDcpMetadata,
    group: dist.ProcessGroup,
    current_output: torch.Tensor | None,
    current_lse: torch.Tensor | None,
) -> torch.Tensor:
    num_tokens, num_heads, head_dim = context_output.shape
    dcp_size = group.size()
    lse = normalize_attention_lse(context_lse, context_output)
    lse.masked_fill_(dcp_metadata.empty_kv_shards[:num_tokens], -torch.inf)

    send_shape = packed_send_shape(context_output, dcp_size)
    send = get_execution_buffer(
        ("DCP_PACKED_A2A_SEND", *send_shape, str(context_output.dtype)),
        lambda: torch.empty(send_shape, dtype=context_output.dtype, device=context_output.device),
    )
    recv = get_execution_buffer(
        ("DCP_PACKED_A2A_RECV", *send_shape, str(context_output.dtype)),
        lambda: torch.empty(send_shape, dtype=context_output.dtype, device=context_output.device),
    )
    merged = get_execution_buffer(
        ("DCP_MERGE_OUT", num_tokens, num_heads // dcp_size, head_dim, str(context_output.dtype)),
        lambda: torch.empty(
            (num_tokens, num_heads // dcp_size, head_dim),
            dtype=context_output.dtype,
            device=context_output.device,
        ),
    )
    pack_dcp_output_lse(context_output, lse, dcp_size, scatter_dim=1, send=send)
    dist.all_to_all_single(recv, send, group=group)
    return fused_dcp_lse_combine(
        recv,
        scatter_dim=1,
        output=merged,
        local_output=current_output,
        local_lse=current_lse,
    )

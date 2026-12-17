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

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import torch
import torch.nn.functional as F
from xllm_kernel.ops.attention.fia import flat_pages, get_fused_attention, has_decode_task_rebind
from xllm_kernel.ops.kv_cache import update_decode_graph_metadata

from xllm.python.model_executor.forward_context import (
    borrow_acl_graph_tensor,
    get_execution_buffer,
    get_execution_workspace,
    get_forward_context,
    get_forward_context_or_none,
    shares_execution_workspace,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xllm.python.attention.backend import AttentionMetadata
    from xllm.python.layers.attention import Attention
    from xllm.python.model_executor.cp_utils import CpContext

_MIN_PAD_HEAD_DIM = 64
_MAX_PAD_HEAD_DIM = 128
_FIA_BLOCK_SIZE = 128


@dataclass(frozen=True, slots=True)
class PagedAttentionGraphState:
    """One entry's paged attention buffers and captured Host parameter lists."""

    # None lets CANN size its own scratch, which is far smaller than the
    # shape-independent maximum the recurrent verifier must reserve.
    workspace: torch.Tensor | None
    # Serial entries allocate outputs inside capture for graph-pool reuse.
    output: torch.Tensor | None
    lse: torch.Tensor
    block_table: torch.Tensor
    query: list[int]
    kv: list[int]


@dataclass(frozen=True, slots=True)
class FIARebindInputs:
    """One captured attention task's addresses, plus the parameters its step shares.

    Every layer of a decode step passes the same lengths, workspace and block
    table, so one prepared executor serves all of them and a layer only has to
    rebind these addresses. The caches are the flat pages the operator reads.
    """

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attention_out: torch.Tensor
    state: PagedAttentionGraphState
    scale: float
    num_key_value_heads: int

    def prepare(self) -> int:
        """Build one executor for the step; zero when the operator refuses a reusable one."""
        token: int = torch.ops.xllm_kernel.fused_infer_attention_decode_rebind_prepare(
            self.query,
            self.key,
            self.value,
            self.state.block_table,
            self.state.query,
            self.state.kv,
            self.scale,
            self.query.size(1),
            self.num_key_value_heads,
            self.state.workspace,
            self.attention_out,
            self.state.lse,
        )
        return token

    def launch(self, token: int) -> None:
        torch.ops.xllm_kernel.fused_infer_attention_decode_rebind_launch(
            token,
            self.query,
            self.key,
            self.value,
            self.attention_out,
            self.state.lse,
        )


def paged_kv_lengths(metadata: AttentionMetadata) -> list[int]:
    block_table = metadata.block_table
    if block_table is None:
        return []
    batch_size = len(metadata.q_cu_seq_lens_host_values) - 1
    kv_lengths = metadata.kv_seq_lens_host_values
    if block_table.dtype != torch.int32 or not block_table.is_contiguous():
        raise ValueError("prepared block table must already be contiguous int32")
    if block_table.shape[0] != batch_size:
        raise ValueError("prepared block table must match the batch")
    if kv_lengths is None or len(kv_lengths) != batch_size:
        raise ValueError("prepared host KV lengths must match the batch")
    return list(kv_lengths)


def fia_query_ends(offsets: Sequence[int]) -> list[int]:
    ends = offsets[1:]
    return ends if isinstance(ends, list) else list(ends)


def mla_device_lengths(
    q_cu_seq_lens: torch.Tensor, kv_seq_lens: torch.Tensor, graph_mode: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    mla_device = kv_seq_lens.device
    actual_seq_kv = kv_seq_lens.to(torch.int32)
    actual_seq_q = q_cu_seq_lens[1:].to(device=mla_device, dtype=torch.int32)
    if graph_mode:
        graph_batch = int(actual_seq_kv.numel())
        query = get_execution_buffer(
            ("MLA_ACTUAL_SEQ_Q", graph_batch, str(mla_device), actual_seq_q.dtype),
            lambda: torch.empty_like(actual_seq_q),
        )
        kv = get_execution_buffer(
            ("MLA_ACTUAL_SEQ_KV", graph_batch, str(mla_device), actual_seq_kv.dtype),
            lambda: torch.empty_like(actual_seq_kv),
        )
        query.copy_(actual_seq_q)
        kv.copy_(actual_seq_kv)
        return query, kv
    return actual_seq_q, actual_seq_kv


@dataclass(frozen=True, slots=True)
class PreparedMlaAttention:
    # Keep final input views and private Host values for one eager Slot.
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    actual_seq_q: torch.Tensor
    actual_seq_kv: torch.Tensor
    query_ends: list[int]
    kv_lengths: list[int]
    has_kv_shard: ClassVar[Literal[False]] = False

    @classmethod
    def prepare(cls, metadata: AttentionMetadata) -> PreparedMlaAttention:
        block_table = metadata.block_table
        if block_table is None:
            raise ValueError("prepared MLA requires a block table for every forward type")
        kv_lengths = paged_kv_lengths(metadata)
        q_offsets = metadata.q_cu_seq_lens_host_values
        batch_size = len(q_offsets) - 1
        query_tensor = metadata.q_cu_seq_lens
        kv_tensor = metadata.kv_seq_lens
        slot_mapping = metadata.slot_mapping
        if kv_tensor is None:
            raise ValueError("prepared MLA requires device KV lengths")
        for tensor in (query_tensor, kv_tensor, slot_mapping):
            if tensor.dtype != torch.int32 or not tensor.is_contiguous() or tensor.device != block_table.device:
                raise ValueError("prepared MLA requires contiguous int32 final input views")
        if query_tensor.shape != (batch_size + 1,) or kv_tensor.shape != (batch_size,):
            raise ValueError("prepared MLA requires B+1 query offsets and B KV lengths for B sequences")
        if not batch_size or slot_mapping.shape != (q_offsets[-1],):
            raise ValueError("prepared MLA query ends must describe all input tokens")
        return cls(
            block_table=block_table,
            slot_mapping=slot_mapping,
            actual_seq_q=query_tensor[1:],
            actual_seq_kv=kv_tensor,
            query_ends=fia_query_ends(q_offsets),
            kv_lengths=kv_lengths,
        )


@dataclass(frozen=True, slots=True)
class PreparedPagedAttention:
    block_table: torch.Tensor | None
    actual_seq_kv: list[int]
    device_kv_lengths: torch.Tensor | None = None
    kv_capacity: int = 0
    query_lengths: list[int] | None = None
    shared_full_block_table: torch.Tensor | None = None
    shared_full_slot_mapping: torch.Tensor | None = None


class FiaWrapper:
    def __init__(self, layer: Attention) -> None:
        self._scale = layer.scale
        self._window = layer.sliding_window
        self._num_kv_heads = layer.num_kv_heads
        self._fused = get_fused_attention()
        self._rope = self._fused.with_separate_rope
        self._paged = self._rope or self._fused
        self._rebind = self._paged is self._rope and has_decode_task_rebind()
        self._mla_query: list[int] | None = None
        self._mla_kv: list[int] | None = None
        self._live: dict[tuple[object, ...], torch.Tensor] = {}

    def reset(self) -> None:
        self._live.clear()
        self._mla_query = self._mla_kv = None

    def _mask(
        self,
        query: torch.Tensor,
        kv_lengths: torch.Tensor,
        key_positions_or_capacity: torch.Tensor | int,
        *,
        causal: bool = False,
        sliding_window: int = 0,
        decode_workspace: bool = False,
    ) -> torch.Tensor:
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
        return mask

    def prepare_mla(self, query: list[int], kv: list[int], *, graph_mode: bool) -> None:
        context = get_forward_context_or_none() if graph_mode else None
        if context is not None and context.execution_state is not None:
            # Deferred task updates keep these lists even when another entry
            # prepares the same backend. Refresh contents on entry activation.
            host_query, host_kv = context.execution_state.mla_fia_lengths
            host_query[:] = query
            host_kv[:] = kv
            query, kv = host_query, host_kv
        self._mla_query = query
        self._mla_kv = kv

    def mla_block(
        self,
        q_latent: torch.Tensor,
        q_pe: torch.Tensor,
        nope_cache: torch.Tensor,
        rope_cache: torch.Tensor,
        block_table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Non-causal compressed MLA with a captured live-device prefix mask.

        FIA's sequence lengths are Host lists captured by value. Keep their
        capacity constant and recompute the mask from Slot KV lengths inside
        capture, so accepted-prefix changes never expose stale cache rows.
        """
        if self._rope is None:
            raise RuntimeError("non-causal MLA requires FIA v2 with separate RoPE support")
        query_ends = self._mla_query
        if not query_ends or block_table.shape[0] != len(query_ends):
            raise ValueError("MLA block attention requires one query and KV length per sequence")
        width = query_ends[0]
        if width <= 0 or any(end != i * width for i, end in enumerate(query_ends, 1)):
            raise ValueError("MLA block attention requires fixed-width queries")
        capacity = block_table.shape[1] * nope_cache.shape[1]
        nope_flat = nope_cache.flatten(2)
        output, _ = self._rope(
            q_latent,
            nope_flat,
            nope_flat,
            query_rope=q_pe,
            key_rope=rope_cache.flatten(2),
            atten_mask=self._mask(q_latent, lengths, capacity),
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=[capacity] * len(query_ends),
            block_table=block_table,
            num_key_value_heads=1,
            scale=self._scale,
            softmax_lse_flag=False,
        )
        return output

    def mla_dense(
        self,
        q_latent: torch.Tensor,
        q_pe: torch.Tensor,
        nope_cache: torch.Tensor,
        rope_cache: torch.Tensor,
        block_table: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Run dense absorbed MLA with FIA v2 and separate RoPE caches."""
        fia = self._rope
        if fia is None:
            raise RuntimeError("dense MLA requires FIA v2 support")
        if self._mla_query is None:
            raise RuntimeError("dense MLA requires query sequence lengths")
        if self._mla_kv is None:
            raise RuntimeError("dense MLA requires KV sequence lengths")

        block_size = nope_cache.size(1)
        nope_flat = nope_cache.view(nope_cache.size(0), block_size, -1)
        rope_flat = rope_cache.view(rope_cache.size(0), block_size, -1)
        causal_span = self._mla_query[-1] > len(self._mla_query)
        common_kwargs = {
            "query_rope": q_pe,
            "key_rope": rope_flat,
            "causal": causal_span,
            "actual_seq_lengths": self._mla_query,
            "actual_seq_lengths_kv": self._mla_kv,
            "block_table": block_table,
            "num_key_value_heads": 1,
            "scale": self._scale,
            "softmax_lse_flag": False,
        }

        context = get_forward_context()
        if context.execution_state is None:
            if context.acl_graph is not None:
                raise RuntimeError("dense MLA graph attention requires an execution entry")
            output, _ = fia.run(q_latent, nope_flat, nope_flat, **common_kwargs)
            return output

        key = (layer_id, q_latent.device, q_latent.dtype, *q_latent.shape)
        output = get_execution_buffer(("MLA_DENSE_OUTPUT", *key), lambda: torch.empty_like(q_latent), shared=True)
        softmax_lse = get_execution_buffer(("MLA_DENSE_LSE", *key), lambda: q_latent.new_empty(0), shared=True)
        workspace = get_execution_buffer(
            ("MLA_DENSE_WORKSPACE", *key),
            lambda: fia.workspace(q_latent, nope_flat, nope_flat, **common_kwargs),
            shared=True,
        )
        if context.acl_graph is None:
            fia.out(q_latent, nope_flat, nope_flat, workspace=workspace, out=[output, softmax_lse], **common_kwargs)
        else:
            context.acl_graph.capture_task(
                fia.out,
                q_latent,
                nope_flat,
                nope_flat,
                rebind=None,
                workspace=workspace,
                out=[output, softmax_lse],
                **common_kwargs,
            )
        return output

    def _options(self, ends: list[int]) -> dict[str, object]:
        causal = bool(ends) and ends[-1] != len(ends)
        return {
            "causal": causal,
            "sliding_window": self._window if causal else 0,
            "scale": self._scale,
        }

    def workspace(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        table: torch.Tensor | None,
        ends: list[int],
        lengths: list[int],
    ) -> torch.Tensor:
        return self._paged.workspace(
            query,
            key,
            value,
            block_table=table,
            actual_seq_lengths=ends,
            actual_seq_lengths_kv=lengths,
            **self._options(ends),
        )

    def cp(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, context: CpContext) -> torch.Tensor:
        output, _ = self._fused(
            query,
            key,
            value,
            causal=True,
            actual_seq_lengths=context.q_cu_seqlens,
            actual_seq_lengths_kv=context.kv_cu_seqlens,
            scale=self._scale,
            softmax_lse_flag=False,
        )
        return output.flatten(1)

    def packed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        ends: Sequence[int],
        kv: Sequence[int] | None,
        table: torch.Tensor | None,
        *,
        causal: bool,
    ) -> torch.Tensor:
        output, _ = self._fused(
            query,
            key,
            value,
            causal=causal,
            sliding_window=self._window,
            block_table=table,
            actual_seq_lengths=ends,
            actual_seq_lengths_kv=ends if kv is None else kv,
            scale=self._scale,
            softmax_lse_flag=False,
        )
        return output.flatten(1)

    def bounded(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        prepared: PreparedPagedAttention,
        table: torch.Tensor | None,
        positions: torch.Tensor | None,
        state: PagedAttentionGraphState | None,
        *,
        causal: bool,
        decode_workspace: bool,
    ) -> torch.Tensor:
        widths = cast("list[int]", prepared.query_lengths)
        # BNSD accepts the explicit mask for a prefix committed on device after Host preparation.
        q = query.view(len(widths), widths[0], *query.shape[1:]).transpose(1, 2).contiguous()
        mask = self._mask(
            q,
            cast("torch.Tensor", prepared.device_kv_lengths),
            prepared.kv_capacity if positions is None else positions,
            causal=causal,
            sliding_window=self._window if positions is not None else 0,
            decode_workspace=decode_workspace,
        )
        if state is not None:
            output = self._graph(q, key, value, state, mask)
        else:
            context = get_forward_context_or_none()
            if positions is not None:
                lengths = [positions.size(-1)] * len(widths)
            elif decode_workspace or (context is not None and context.acl_graph is not None):
                lengths = [prepared.kv_capacity] * len(widths)
            else:
                lengths = prepared.actual_seq_kv
            output, _ = self._fused(
                q,
                key,
                value,
                atten_mask=mask,
                block_table=table,
                actual_seq_lengths=widths,
                actual_seq_lengths_kv=lengths,
                scale=self._scale,
                softmax_lse_flag=False,
            )
        return output.transpose(1, 2).reshape(query.size(0), -1)

    def decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        table: torch.Tensor | None,
        ends: list[int],
        lengths: list[int],
        state: PagedAttentionGraphState | None,
    ) -> torch.Tensor:
        context = get_forward_context()
        if context.acl_graph is not None or (context.execution_state is not None and state is not None):
            if state is None:
                raise RuntimeError("ACL graph output buffer is not prepared")
            return self._graph(query, key, value, state).flatten(1)
        output, _ = self._paged.run(
            query,
            key,
            value,
            actual_seq_lengths=ends,
            actual_seq_lengths_kv=lengths,
            block_table=table,
            **self._options(ends),
        )
        return output.flatten(1)

    def _graph(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        state: PagedAttentionGraphState,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        graph = get_forward_context().acl_graph
        output = state.output if state.output is not None else torch.empty_like(query)
        borrow = graph is not None and state.output is None
        captured_output = borrow_acl_graph_tensor(output) if borrow else output
        if borrow and mask is not None:
            mask = borrow_acl_graph_tensor(mask)
        op = self._paged.out if mask is None else self._fused.out
        options = (
            self._options(state.query)
            if mask is None
            else {"atten_mask": mask, "scale": self._scale, "softmax_lse_flag": False}
        )
        options.update(
            actual_seq_lengths=state.query,
            actual_seq_lengths_kv=state.kv,
            block_table=state.block_table,
            workspace=state.workspace,
            out=[captured_output, state.lse],
        )
        if graph is None:
            op(query, key, value, **options)
            return output
        captured_query = borrow_acl_graph_tensor(query) if borrow else query
        rebind = None
        if mask is None and self._rebind and not options["causal"]:
            flat_key, flat_value = flat_pages(key, value)
            rebind = FIARebindInputs(
                query=captured_query,
                key=flat_key,
                value=flat_value,
                attention_out=captured_output,
                state=state,
                scale=self._scale,
                num_key_value_heads=self._num_kv_heads,
            )
        graph.capture_task(op, captured_query, key, value, rebind=rebind, **options)
        return output


def vision_fusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    actual_seq_lengths: list[int],
) -> torch.Tensor:
    head_dim = q.shape[-1]
    if _MIN_PAD_HEAD_DIM < head_dim < _MAX_PAD_HEAD_DIM:
        q, k, v = (F.pad(tensor, (0, _MAX_PAD_HEAD_DIM - head_dim)) for tensor in (q, k, v))
    output, _ = get_fused_attention()(
        query=q.contiguous(),
        key=k.contiguous(),
        value=v.contiguous(),
        block_size=_FIA_BLOCK_SIZE,
        actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths,
        scale=head_dim**-0.5,
    )
    return output[..., :head_dim]


__all__ = [
    "update_decode_graph_metadata",
    "vision_fusion_attention",
]

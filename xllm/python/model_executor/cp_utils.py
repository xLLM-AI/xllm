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

"""Context-Parallel (CP) sequence sharding for the Python model executor.

CP splits a single request's tokens along the sequence dimension across the CP
group so each rank runs attention over its own shard. This module owns the pure
index math: it turns per-sequence lengths into the shard/restore indices plus
the packed query/KV gather indices that one FIA call consumes.

Sharding is *zigzag* (head-tail balanced): each sequence is padded up to a
multiple of ``2 * cp_size`` and cut into ``2 * cp_size`` equal chunks; rank ``r``
owns chunk ``r`` (an early, short-prefix segment) paired with chunk
``2 * cp_size - 1 - r`` (a late, long-prefix segment). Under causal attention a
late token attends far more KV than an early one, so pairing a low chunk with
the mirrored high chunk equalizes per-rank attention work — the load imbalance
of a plain contiguous split (rank ``r`` attends ``(r+1)/cp_size`` of the
sequence) is gone.

Attention is computed against the *full* sequence: ``cp_merge_rows`` /
``cp_gather_kv`` all-gather every rank's shard, so each rank reconstructs the
complete global-order KV and then attends its two owned segments over their
exact causal prefixes. Both segments are contiguous real ranges, so a single
FIA call with per-segment ``actual_seq_lengths`` and ``sparse_mode=3``
(right-aligned causal) masks every row exactly, with no custom mask.

The zigzag index math (shard/restore/query/KV gather indices) is built by the
``xllm_kernel::build_cp_context`` C++ op. The shard/merge functions here use torch
index ops so ``merge(all_gather(shard(x))) == x`` holds by construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention.cp import build_cp_context as _build_cp_indices

from xllm.python import distributed

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata


def cp_host_seq_lens(
    metadata: AttentionMetadata,
    *,
    include_prefix: bool,
) -> tuple[list[int], list[int]] | None:
    """Per-sequence query and KV lengths for the packed prefill batch.

    Read the host-side, non-cumulative lengths without a D2H copy. MLA chunked
    prefill keeps the full KV length so its cached prefix is visible; non-MLA
    CP preserves the existing query-only contract by using the query length for
    both values. Returns None when a required field is absent.
    """
    q_lens = metadata.q_seq_lens_host
    kv_lens = metadata.kv_seq_lens_host if include_prefix else q_lens
    if q_lens is None or kv_lens is None:
        return None
    vectors = (("query", q_lens), ("KV", kv_lens)) if include_prefix else (("query", q_lens),)
    for name, lengths in vectors:
        if lengths.device.type != "cpu" or lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64):
            message = f"CP {name} host lengths must be a CPU int32/int64 vector"
            raise ValueError(message)
    query = cast("list[int]", q_lens.tolist())  # pyright: ignore[reportUnknownMemberType]
    return query, cast("list[int]", kv_lens.tolist()) if include_prefix else query  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class CpContext:
    """Per-forward CP sharding plan (zigzag head-tail split).

    All index tensors live on the target device and use int64 (torch gather /
    index_select require int64 indices). Sequence-length metadata retains host
    int lists for FIA interfaces that require them and prebuilds the device
    int32 forms consumed by sparse MLA. Cumulative lengths omit a leading 0.
    """

    cp_size: int
    cp_rank: int
    # Number of (padded) rows this rank holds; identical across ranks so
    # all_gather is well-formed. Layout per sequence: [first-half chunk_len
    # rows, second-half chunk_len rows].
    total_local: int
    # [total_local] global row for each local row, or -1 for a padding row.
    shard_index: torch.Tensor
    # [total_local] shard_index with -1 replaced by 0 so it is a valid gather
    # index; pair with shard_valid_mask to zero padding rows afterwards.
    shard_gather_index: torch.Tensor
    # [total_local] True for real tokens, False for padding rows.
    shard_valid_mask: torch.Tensor
    # [total_global] index into the rank-major all-gather output that restores
    # the original global token order.
    restore_index: torch.Tensor
    # [total_real_local] local rows carrying a real token (this rank's queries),
    # packed per (sequence, half) in local order. Selects the FIA query rows
    # from the local packed hidden and, reused as a scatter index, writes the
    # FIA output back into the [total_local] layout (padding rows stay zero).
    query_index: torch.Tensor
    # FIA host actual_seq_lengths: real query count of each non-empty
    # (sequence, half) segment, cumulative.
    q_cu_seqlens: list[int]
    # Device form consumed by sparse MLA in every layer.
    q_cu_seqlens_tensor: torch.Tensor
    # [sum(kv_cu_seqlens)] index into the global-order KV selecting each
    # segment's causal prefix [0, prefix_len), packed in the same segment order
    # as query_index.
    kv_gather_index: torch.Tensor
    # FIA actual_seq_lengths_kv: causal-prefix length of each segment,
    # cumulative. prefix_len == segment_start + query_count, so with
    # sparse_mode=3 query row i attends KV [0, segment_start + i] exactly.
    kv_cu_seqlens: list[int]
    # Original block-table row for each non-empty (sequence, half) segment.
    segment_seq_indices: torch.Tensor
    # Host absolute KV prefix length for each non-empty (sequence, half)
    # segment.
    segment_kv_seq_lens: list[int]
    # Device form consumed by sparse MLA in every layer.
    segment_kv_seq_lens_tensor: torch.Tensor
    # True when this forward extends an existing paged-cache prefix.
    has_prefix: bool


def build_cp_context(
    q_seq_lens: Sequence[int],
    kv_seq_lens: Sequence[int],
    cp_size: int,
    cp_rank: int,
    device: torch.device,
) -> CpContext:
    """Build a zigzag CP context from per-sequence lengths.

    ``q_seq_lens`` and ``kv_seq_lens`` are per-request lengths in packed batch
    order. Their difference is the already-cached prefix for chunked prefill.
    The index math runs in the ``xllm_kernel::build_cp_context`` C++ op (host
    scalar loops are far cheaper there than in Python on the prefill critical
    path); this wrapper just packs the returned tensors into a ``CpContext``.
    Returns index tensors on ``device``.
    """
    (
        shard_index,
        shard_gather_index,
        shard_valid_mask,
        restore_index,
        query_index,
        kv_gather_index,
        q_cu_seqlens,
        kv_cu_seqlens,
        segment_seq_indices,
        segment_kv_seq_lens,
        total_local,
    ) = _build_cp_indices(
        q_seq_lens,
        kv_seq_lens,
        cp_size,
        cp_rank,
        device,
    )

    return CpContext(
        cp_size=index(cp_size),
        cp_rank=index(cp_rank),
        total_local=total_local,
        shard_index=shard_index,
        shard_gather_index=shard_gather_index,
        shard_valid_mask=shard_valid_mask,
        restore_index=restore_index,
        query_index=query_index,
        q_cu_seqlens=q_cu_seqlens,
        q_cu_seqlens_tensor=torch.tensor(q_cu_seqlens, dtype=torch.int32, device=device),
        kv_gather_index=kv_gather_index,
        kv_cu_seqlens=kv_cu_seqlens,
        segment_seq_indices=segment_seq_indices,
        segment_kv_seq_lens=segment_kv_seq_lens,
        segment_kv_seq_lens_tensor=torch.tensor(
            segment_kv_seq_lens,
            dtype=torch.int32,
            device=device,
        ),
        has_prefix=any(kv != q for q, kv in zip(q_seq_lens, kv_seq_lens, strict=True)),
    )


def _shard_valid_mask_view(x: torch.Tensor, ctx: CpContext, row_dim: int = 0) -> torch.Tensor:
    """View the row-validity mask broadcastable to ``x``'s shape."""
    mask_shape = [1 if dim != row_dim else ctx.shard_valid_mask.shape[0] for dim in range(x.dim())]
    return ctx.shard_valid_mask.view(mask_shape)


def cp_shard_rows(x: torch.Tensor, ctx: CpContext) -> torch.Tensor:
    """Select this rank's rows from a global packed tensor ``[T_global, ...]``.

    Padding rows are zeroed. Returns ``[total_local, ...]``.
    """
    local = x.index_select(0, ctx.shard_gather_index)
    # Always apply the mask. Guarding on
    # ``bool(mask.all())`` would force a device->host sync on the prefill
    # critical path. Multiplication cannot clear a nonfinite gathered row:
    # NaN * 0 and Inf * 0 remain NaN on a rank owning only padding.
    return local.masked_fill(~_shard_valid_mask_view(x, ctx), 0)


def cp_zero_fill_local_rows(x: torch.Tensor, ctx: CpContext, *, leading_seq_dim: bool) -> torch.Tensor:
    """Zero rows that fall outside this rank's local query span.

    Use after a sharded projection (o_proj) whose output still carries padding
    rows: downstream CP consumers assume padding contributes exact zeros.
    ``leading_seq_dim`` selects whether the row axis is dim 0 (packed) or 1
    ([batch, local_seq, ...]).
    """
    return x.masked_fill(~_shard_valid_mask_view(x, ctx, row_dim=1 if leading_seq_dim else 0), 0)


def cp_shard_positions(positions: torch.Tensor, ctx: CpContext) -> torch.Tensor:
    """Shard 1-D position ids; padding positions become 0."""
    local = positions.index_select(0, ctx.shard_gather_index)
    return local * ctx.shard_valid_mask.to(local.dtype)


def cp_merge_rows(local: torch.Tensor, ctx: CpContext) -> torch.Tensor:
    """Reassemble the global packed tensor from this rank's local shard.

    All-gathers the rank-major shards over the CP group then restores the
    original global token order. Returns ``[T_global, ...]``.
    """
    gathered = distributed.all_gather(local, 0, ctx.cp_size, "cp")
    return gathered.index_select(0, ctx.restore_index)


def cp_gather_kv(local_kv: torch.Tensor, ctx: CpContext) -> torch.Tensor:
    """All-gather this rank's KV shard back to full global token order.

    ``local_kv`` is ``[total_local, ...]`` (this rank's padded segments of every
    sequence). Returns ``kv_global`` ``[T_global, ...]``: the complete sequence
    in original token order. The caller uses this request-local intermediate to
    write only owner-local persistent cache slots and to construct the current
    attention view; it does not make the persistent cache replicated.

    Identical all-gather + restore as :func:`cp_merge_rows`; kept as a named
    alias to document the KV-gather intent at the attention call site.
    """
    return cp_merge_rows(local_kv, ctx)

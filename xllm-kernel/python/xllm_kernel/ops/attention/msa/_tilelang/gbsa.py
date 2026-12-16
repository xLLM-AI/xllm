# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax-M3 paged GBSA for 4, 8 or 16 local query heads sharing one KV head."""

from typing import TYPE_CHECKING

import tilelang
import torch
from tilelang import language as T
from tilelang.intrinsics import make_nz_layout, make_zn_layout
from torch import Tensor

from .gbsa_decode import _EXPERT, decode
from .index_score_layout import page_matrix

if TYPE_CHECKING:
    from tilelang.jit import JITKernel
    from tvm.tir import PrimFunc


@tilelang.jit(out_idx=[8], workspace_idx=[9, 10, 11], target="ascendc", pass_configs=_EXPERT)
def _paged_gbsa(
    cores: int,
    pack: int,
    group: int,
    groups: int,
    streaming: bool,
    pool: int,
    k_pitch: int,
    v_pitch: int,
    cu_dtype: str,
    scale: float,
    num_q_heads: int = 16,
) -> "PrimFunc":
    q_len = T.symbolic("q_len")
    batch = T.symbolic("batch")
    table_width = T.symbolic("table_width")
    query_shape = [q_len, num_q_heads, 128]
    k_rows = (pool - 1) * k_pitch + 128
    v_rows = (pool - 1) * v_pitch + 128
    heads = max(16, num_q_heads * pack)
    # Keep the Cube fragment aligned while both vector lanes share the live rows.
    live_heads = num_q_heads if streaming else heads
    compact = live_heads < heads
    half = live_heads // 2
    width = group * 128
    # Publish P[g] before consuming PV[g-1]. Alternate both buffers to
    # protect the old tile while its consumer is still running.
    slots = 2 if streaming else 1
    prob_shape = [cores * slots, live_heads, width]
    dtype = "bfloat16"
    fp32 = "float32"

    @T.prim_func
    def main(
        query: T.Tensor(query_shape, dtype),  # type: ignore
        flat_k: T.Tensor([k_rows, 128], dtype),  # type: ignore
        flat_v: T.Tensor([v_rows, 128], dtype),  # type: ignore
        block_table: T.Tensor([batch, table_width], "int32"),  # type: ignore
        cu_seqlens_q: T.Tensor([batch + 1], cu_dtype),  # type: ignore
        seq_lens: T.Tensor([batch], "int32"),  # type: ignore
        indices: T.Tensor([1, q_len, 16], "int32"),  # type: ignore
        counts: T.Tensor([1, q_len], "int32"),  # type: ignore
        output: T.Tensor(query_shape, dtype),  # type: ignore
        workspace_qk: T.Tensor(prob_shape, fp32),  # type: ignore
        workspace_p: T.Tensor(prob_shape, dtype),  # type: ignore
        workspace_pv: T.Tensor([cores * slots, live_heads, 128], fp32),  # type: ignore
    ):
        with T.Kernel(cores, is_npu=True) as (cid, vid):
            # Stride selects the physical page. Each transfer stays inside that page.
            keys = T.decl_buffer([pool, 128, 128], dtype, data=flat_k.data, strides=[k_pitch * 128, 128, 1])
            values = T.decl_buffer([pool, 128, 128], dtype, data=flat_v.data, strides=[v_pitch * 128, 128, 1])
            # L1 is a matrix. Expose both tokens' heads as rows for the ND-to-NZ DMA.
            flat_q = T.decl_buffer([q_len * num_q_heads, 128], dtype, data=query.data, scope="global")
            mma_q_l1 = T.alloc_L1([heads, 128], dtype)
            k_l1 = T.alloc_L1([2, 128, 128], dtype)
            mma_p_l1 = T.alloc_L1([2, heads, 128], dtype)
            v_l1 = T.alloc_L1([2, 128, 128], dtype)
            tail_l1 = T.alloc_L1([128, 128], dtype)
            T.annotate_layout(
                {
                    mma_q_l1: make_zn_layout(mma_q_l1),
                    k_l1: make_nz_layout(k_l1),
                    mma_p_l1: make_zn_layout(mma_p_l1),
                    v_l1: make_zn_layout(v_l1),
                    tail_l1: make_zn_layout(tail_l1),
                }
            )
            # Q stays in L0A for the row. Two BF16 KV pages fill exactly 64 KiB of L0B.
            q_l0a = T.alloc_L0A([heads, 128], dtype)
            p_l0a = T.alloc_L0A([2, heads, 128], dtype)
            kv_l0b = T.alloc_L0B([2, 128, 128], dtype)
            mma_qk = T.alloc_L0C([2, heads, 128], fp32)
            mma_pv = T.alloc_L0C([heads, 128], fp32)
            q_l1 = T.alloc_L1([heads, 128], dtype)
            p_l1 = T.alloc_L1([heads, width], dtype)
            kv_l1 = T.alloc_L1([width, 128], dtype)
            qk = T.alloc_L0C([heads, width], fp32)
            pv = T.alloc_L0C([heads, 128], fp32)
            scores = T.alloc_ub([half, width], fp32)
            wide = T.alloc_ub([half, width], fp32)
            prob = T.alloc_ub([half, width], dtype)
            scratch = T.alloc_ub([half, 128], fp32)
            acc = T.alloc_ub([half, 128], fp32)
            io = T.alloc_ub([half, 128], dtype)
            maximum = T.alloc_ub([half, 1], fp32)
            previous = T.alloc_ub([half, 1], fp32)
            norm = T.alloc_ub([half, 1], fp32)
            page_sum = T.alloc_ub([half, 1], fp32)
            positions = T.alloc_ub([1, width], fp32)
            mask = T.alloc_ub([pack * width], "uint8")

            # Carry the round-robin cursor across request boundaries, including empty requests.
            cursor = T.alloc_var("int32", init=cid)
            row = T.alloc_var("int32")
            for b in T.serial(batch):
                begin = T.cast(cu_seqlens_q[b], "int32")
                end = T.cast(cu_seqlens_q[b + 1], "int32")
                length = seq_lens[b]
                prefix = length - end
                first_kv = prefix + begin
                # For an odd prefix spanning multiple pages, peel off the first row.
                # Each remaining pair then fits in one 128-token page. Once all
                # visible plans are sparse, no two rows can use this dense shortcut.
                phase = T.if_then_else(
                    (pack == 2) and (first_kv >= 0) and (first_kv < 2048) and (length > (first_kv // 128 + 1) * 128),
                    first_kv % 2,
                    0,
                )
                # The last request also owns zero-output rows past cu_seqlens_q[-1].
                request_stop = T.if_then_else(b + 1 == batch, q_len, end)
                request_jobs = (request_stop - begin + phase + pack - 1) // pack
                while cursor < request_jobs:
                    start = begin + cursor * pack - phase
                    base = T.max(begin, start)
                    stop = T.min(start + pack, request_stop)
                    row = base
                    while row < stop:
                        # Only full ascending plans on the same causal page are identical.
                        visible = (prefix + row) // 128 + 1
                        last_slot = T.max(0, T.min(visible - 1, 15))
                        span = T.alloc_var("int32")
                        span = T.if_then_else(
                            (pack == 2)
                            and (row + 1 < stop)
                            and (row + 1 < end)
                            and (prefix + row >= 0)
                            and ((prefix + row + 1) // 128 + 1 == visible)
                            and (counts[0, row] == visible)
                            and (counts[0, stop - 1] == visible)
                            and (indices[0, row, last_slot] == visible - 1)
                            and (indices[0, stop - 1, last_slot] == visible - 1),
                            2,
                            1,
                        )
                        count = T.alloc_var("int32")
                        count = T.if_then_else(
                            (row < end) and (prefix + row >= 0),
                            T.min(T.max(counts[0, row], 0), 16),
                            0,
                        )
                        # An ascending list may end in future pages. Trim before either
                        # core dereferences the page table or signals the other core.
                        page_end = T.min(table_width, (prefix + row) // 128 + 1)
                        while count > 0 and indices[0, row, T.max(count - 1, 0)] >= page_end:
                            count = count - 1
                        with T.Scope("C"):
                            # Packed rows share the longer visible prefix. The vector
                            # side masks the last token for the earlier query.
                            limit_c = prefix + row + span
                            if slots == 2:
                                # A pair of L1 slots lets page i+1 load as page i enters L0.
                                # MMA releases both L0B slots. FIX releases QK slots 0/1
                                # independently of the group accumulator used by PV (2).
                                for slot in T.unroll(2):
                                    T.set_flag("MTE1", "MTE2", slot)
                                    T.set_flag("MTE1", "MTE2", 2 + slot)
                                    T.set_flag("M", "MTE1", slot)
                                    T.set_flag("FIX", "M", slot)
                                T.set_flag("FIX", "M", 2)
                                T.copy(flat_q[base * num_q_heads : stop * num_q_heads, :], mma_q_l1)
                                T.set_flag("MTE2", "MTE1", 2)
                                T.wait_flag("MTE2", "MTE1", 2)
                                T.copy(mma_q_l1, q_l0a)

                                for g in T.serial(groups + 1):
                                    first = g * group
                                    if first < count:
                                        for i in T.serial(T.min(group, count - first)):
                                            side = i % 2
                                            logical = indices[0, row, first + i]
                                            physical = block_table[b, logical]
                                            rows = T.min(128, limit_c - logical * 128)
                                            T.wait_flag("MTE1", "MTE2", side)
                                            T.copy(keys[T.cast(physical, "int64"), :rows, :], k_l1[side, :, :])
                                            T.set_flag("MTE2", "MTE1", 0)

                                            T.wait_flag("M", "MTE1", side)
                                            T.wait_flag("MTE2", "MTE1", 0)
                                            T.copy(k_l1[side, :, :], kv_l0b[side, :, :], transpose=True)
                                            T.set_flag("MTE1", "MTE2", side)
                                            T.set_flag("MTE1", "M", side)
                                            T.wait_flag("MTE1", "M", side)
                                            T.wait_flag("FIX", "M", side)
                                            T.mma(q_l0a, kv_l0b[side, :, :], mma_qk[side, :, :], init=True)
                                            T.set_flag("M", "MTE1", side)
                                            T.set_flag("M", "FIX", side)

                                            # The intervening PV waits for P[g], so QK[g+2]
                                            # can safely reuse QK[g]'s workspace.
                                            T.wait_flag("M", "FIX", side)
                                            T.copy(
                                                mma_qk[side, :live_heads, :],
                                                workspace_qk[cid * 2 + g % 2, :, i * 128 : (i + 1) * 128],
                                            )
                                            T.set_flag("FIX", "M", side)
                                        T.set_cross_flag("FIX", (g % slots) * 4)

                                    if g > 0 and first - group < count:
                                        # Keep the whole preceding group's PV in one FP32
                                        # accumulator, in ascending logical-page order.
                                        T.wait_flag("FIX", "M", 2)
                                        for i in T.serial(T.min(group, count - (first - group))):
                                            side = i % 2
                                            logical = indices[0, row, first - group + i]
                                            physical = block_table[b, logical]
                                            rows = T.min(128, limit_c - logical * 128)
                                            T.wait_flag("MTE1", "MTE2", 2 + side)
                                            # Only the final page can be partial. Use a base
                                            # address so GM-to-L1 also clears the unused rows.
                                            if rows < 128:
                                                T.copy(values[T.cast(physical, "int64"), :rows, :], tail_l1)
                                            else:
                                                T.copy(values[T.cast(physical, "int64"), :, :], v_l1[side, :, :])
                                            if i == 0:
                                                T.wait_cross_flag(1 + ((g - 1) % 2) * 4)
                                            T.copy(
                                                workspace_p[cid * 2 + (g - 1) % 2, :, i * 128 : (i + 1) * 128],
                                                mma_p_l1[side, :, :],
                                            )
                                            T.set_flag("MTE2", "MTE1", 1)

                                            T.wait_flag("M", "MTE1", side)
                                            T.wait_flag("MTE2", "MTE1", 1)
                                            if rows < 128:
                                                T.copy(tail_l1, kv_l0b[side, :, :])
                                            else:
                                                T.copy(v_l1[side, :, :], kv_l0b[side, :, :])
                                            T.copy(mma_p_l1[side, :, :], p_l0a[side, :, :])
                                            T.set_flag("MTE1", "MTE2", 2 + side)
                                            T.set_flag("MTE1", "M", side)
                                            T.wait_flag("MTE1", "M", side)
                                            T.mma(p_l0a[side, :, :], kv_l0b[side, :, :], mma_pv, init=(i == 0))
                                            T.set_flag("M", "MTE1", side)
                                        T.set_flag("M", "FIX", 2)
                                        T.wait_flag("M", "FIX", 2)
                                        T.copy(
                                            mma_pv[:live_heads, :],
                                            workspace_pv[cid * 2 + (g - 1) % 2, :, :],
                                        )
                                        T.set_flag("FIX", "M", 2)
                                        T.set_cross_flag("FIX", 2 + ((g - 1) % 2) * 4)
                                for slot in T.unroll(2):
                                    T.wait_flag("MTE1", "MTE2", slot)
                                    T.wait_flag("MTE1", "MTE2", 2 + slot)
                                    T.wait_flag("M", "MTE1", slot)
                                    T.wait_flag("FIX", "M", slot)
                                T.wait_flag("FIX", "M", 2)
                            else:
                                # gemm_v0 already orders L1 reuse and FIX with hardware events.
                                # The base L1 copy zero-fills rows outside the real query slice.
                                if pack == 2 and num_q_heads == 4:
                                    # Separate the two tokens so each AIV owns one causal limit.
                                    T.copy(flat_q[base * 4 : base * 4 + 4, :], q_l1[:8, :])
                                    if base + 1 < stop:
                                        T.copy(flat_q[base * 4 + 4 : base * 4 + 8, :], q_l1[8:, :])
                                else:
                                    T.copy(flat_q[base * num_q_heads : stop * num_q_heads, :], q_l1)
                                for g in T.serial(groups + 1):
                                    first = g * group
                                    if first < count:
                                        # Only the final group can contain partial pages.
                                        if first + group < count:
                                            for i in T.serial(group):
                                                logical = indices[0, row, first + i]
                                                physical = block_table[b, logical]
                                                T.copy(
                                                    keys[T.cast(physical, "int64"), :, :],
                                                    kv_l1[i * 128 : (i + 1) * 128, :],
                                                )
                                        elif first > 0:
                                            # The prior group filled every row. A masked suffix
                                            # can retain valid data from the preceding group.
                                            for i in T.serial(T.min(group, count - first)):
                                                logical = indices[0, row, first + i]
                                                physical = block_table[b, logical]
                                                rows = T.min(128, limit_c - logical * 128)
                                                T.copy(
                                                    keys[T.cast(physical, "int64"), :rows, :],
                                                    kv_l1[i * 128 : (i + 1) * 128, :],
                                                )
                                        else:
                                            for i in T.unroll(group):
                                                if first + i < count:
                                                    logical = indices[0, row, first + i]
                                                    physical = block_table[b, logical]
                                                    rows = T.min(128, limit_c - logical * 128)
                                                    T.copy(
                                                        keys[T.cast(physical, "int64"), :rows, :],
                                                        kv_l1[i * 128 : (i + 1) * 128, :],
                                                    )
                                        T.gemm_v0(
                                            q_l1,
                                            kv_l1,
                                            qk,
                                            transpose_B=True,
                                            init=True,
                                            kL0Size=128 // group,
                                        )
                                        # Keep one QK tile ahead of the vector softmax.
                                        if g > 0:
                                            T.wait_cross_flag(4)
                                        T.copy(qk, workspace_qk[cid, :, :])
                                        T.set_cross_flag("FIX", (g % slots) * 4)
                                    if g > 0 and first - group < count:
                                        # Only the final group can contain partial pages.
                                        if first < count:
                                            for i in T.serial(group):
                                                logical = indices[0, row, first - group + i]
                                                physical = block_table[b, logical]
                                                T.copy(
                                                    values[T.cast(physical, "int64"), :, :],
                                                    kv_l1[i * 128 : (i + 1) * 128, :],
                                                )
                                        elif first > group:
                                            # The prior group filled every row. A masked suffix
                                            # can retain valid data from the preceding group.
                                            for i in T.serial(T.min(group, count - (first - group))):
                                                logical = indices[0, row, first - group + i]
                                                physical = block_table[b, logical]
                                                rows = T.min(128, limit_c - logical * 128)
                                                T.copy(
                                                    values[T.cast(physical, "int64"), :rows, :],
                                                    kv_l1[i * 128 : (i + 1) * 128, :],
                                                )
                                        else:
                                            for i in T.unroll(group):
                                                if first - group + i < count:
                                                    logical = indices[0, row, first - group + i]
                                                    physical = block_table[b, logical]
                                                    rows = T.min(128, limit_c - logical * 128)
                                                    T.copy(
                                                        values[T.cast(physical, "int64"), :rows, :],
                                                        kv_l1[i * 128 : (i + 1) * 128, :],
                                                    )
                                        T.wait_cross_flag(1)
                                        T.copy(workspace_p[cid, :, :], p_l1)
                                        T.gemm_v0(p_l1, kv_l1, pv, init=True, kL0Size=128)
                                        T.copy(pv, workspace_pv[cid, :, :])
                                        T.set_cross_flag("FIX", 2)
                            T.barrier_all()

                        with T.Scope("V"):
                            h = vid * half
                            token = base + vid * (pack - 1)
                            col = vid * (2 - pack) * half
                            limit = prefix + T.if_then_else(span == 2, token, row) + 1
                            T.tile.fill(acc, 0.0)
                            if slots == 1:
                                T.tile.fill(maximum, -T.infinity(fp32))
                                T.tile.fill(norm, 0.0)
                            T.tile.createvecindex(positions, 0.0)
                            T.pipe_barrier("V")
                            for g in T.serial(groups):
                                first = g * group
                                if first < count:
                                    # Only the final selected page can be partial.
                                    last = T.min(first + group, count) - 1
                                    tail = T.min(limit - indices[0, row, last] * 128, 128)
                                    valid = (last - first) * 128 + tail
                                    if slots == 2 and g > 0:
                                        T.set_flag("V", "MTE2", 0)
                                        T.wait_flag("V", "MTE2", 0)
                                    T.wait_cross_flag((g % slots) * 4)
                                    T.copy(workspace_qk[cid * slots + g % slots, h : h + half, :], scores)
                                    if slots == 1 and first + group < count:
                                        T.set_cross_flag("MTE2", 4)
                                    T.set_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE2", "V", 0)
                                    T.tile.mul(scores, scores, scale)
                                    T.pipe_barrier("V")
                                    if valid < width:
                                        T.tile.broadcast(wide, positions)
                                        T.pipe_barrier("V")
                                        T.tile.compare(mask, wide, T.float32(valid), "LT")
                                        T.pipe_barrier("V")
                                        T.tile.select(
                                            scores,
                                            mask,
                                            scores,
                                            -T.infinity(fp32),
                                            "VSEL_TENSOR_SCALAR_MODE",
                                        )
                                        T.pipe_barrier("V")

                                    if slots == 2 and g == 0:
                                        # No earlier group contributes to the first softmax.
                                        T.reduce_max(scores, maximum, dim=-1)
                                        T.pipe_barrier("V")
                                        T.tile.broadcast(wide, maximum)
                                        T.pipe_barrier("V")
                                    else:
                                        if compact:
                                            # DataCopy requires a full 32-byte block. Copy two or four
                                            # live FP32 maxima with a vector instruction instead.
                                            T.tile.mul(previous, maximum, 1.0)
                                        else:
                                            T.copy(maximum, previous)
                                        T.pipe_barrier("V")
                                        T.reduce_max(scores, maximum, dim=-1)
                                        T.pipe_barrier("V")
                                        T.tile.max(maximum, maximum, previous)
                                        T.pipe_barrier("V")
                                        T.tile.sub(previous, previous, maximum)
                                        T.tile.broadcast(wide, maximum)
                                        T.pipe_barrier("V")
                                        T.tile.exp(previous, previous)
                                    T.tile.sub(scores, scores, wide)
                                    T.pipe_barrier("V")
                                    T.tile.exp(scores, scores)
                                    T.pipe_barrier("V")
                                    if slots == 2 and g > 0:
                                        T.wait_flag("MTE3", "V", 0)
                                    T.tile.cast(prob, scores, "CAST_RINT", half * width)
                                    T.set_flag("V", "MTE3", 0)
                                    T.wait_flag("V", "MTE3", 0)
                                    slot = g % slots
                                    T.copy(prob, workspace_p[cid * slots + slot, h : h + half, :])
                                    T.set_cross_flag("MTE3", 1 + slot * 4)
                                    if slots == 2 and first + group < count:
                                        T.set_flag("MTE3", "V", 0)

                                    # Correct the accumulator while Cube computes PV.
                                    if slots == 2 and g == 0:
                                        T.reduce_sum(scores, norm, dim=-1)
                                        T.pipe_barrier("V")
                                    else:
                                        T.reduce_sum(scores, page_sum, dim=-1)
                                        T.tile.mul(norm, norm, previous)
                                        T.pipe_barrier("V")
                                        T.tile.add(norm, norm, page_sum)
                                        # Preserve (acc + PV[g-1]) * exp(max[g-1] - max[g]).
                                        if slots == 2 and g > 0:
                                            prev = (g - 1) % slots
                                            T.set_flag("V", "MTE2", 0)
                                            T.wait_flag("V", "MTE2", 0)
                                            T.wait_cross_flag(2 + prev * 4)
                                            T.copy(workspace_pv[cid * slots + prev, h : h + half, :], scratch)
                                            T.set_flag("MTE2", "V", 0)
                                            T.wait_flag("MTE2", "V", 0)
                                            T.tile.add(acc, acc, scratch)
                                            T.pipe_barrier("V")
                                        T.tile.broadcast(scratch, previous)
                                        T.pipe_barrier("V")
                                        T.tile.mul(acc, acc, scratch)
                                    if slots == 1 or first + group >= count:
                                        T.set_flag("V", "MTE2", 0)
                                        T.wait_flag("V", "MTE2", 0)
                                        T.wait_cross_flag(2 + slot * 4)
                                        T.copy(workspace_pv[cid * slots + slot, h : h + half, :], scratch)
                                        T.set_flag("MTE2", "V", 0)
                                        T.wait_flag("MTE2", "V", 0)
                                        T.tile.add(acc, acc, scratch)
                                        T.pipe_barrier("V")
                            if count > 0:
                                T.tile.broadcast(scratch, norm)
                                T.pipe_barrier("V")
                                T.tile.div(acc, acc, scratch)
                                T.pipe_barrier("V")
                            T.tile.cast(io, acc, "CAST_RINT", half * 128)
                            T.set_flag("V", "MTE3", 0)
                            T.wait_flag("V", "MTE3", 0)
                            if span == 2 or token == row:
                                if num_q_heads == 16 or compact:
                                    T.copy(io, output[token, col : col + half, :])
                                elif pack == 2 or vid == 0:
                                    # Both lanes complete the same pipeline; only real heads store.
                                    T.copy(io[:num_q_heads, :], output[token, :, :])
                            T.barrier_all()
                        row = row + span
                    cursor = cursor + cores
                cursor = cursor - request_jobs

    return main


def _compile(
    total: int,
    batch: int,
    width: int,
    pool: int,
    k_pitch: int,
    v_pitch: int,
    cu_dtype: str,
    scale: float,
    num_q_heads: int = 16,
) -> "JITKernel":
    # TileLang caches the factory arguments. Keep live extents out of that key.
    if total == 1:
        return decode(pool, k_pitch, v_pitch, cu_dtype, scale, num_q_heads)
    # Pair rows for prefix-heavy prefills. On a long KV cache, independent
    # sparse plans usually make one row per job cheaper.
    short_prefix = width * 128 - total < 15 * 128
    pair_rows = (num_q_heads == 16 and batch == 1 and width <= 16) or (total >= 48 and short_prefix)
    pack = 2 if pair_rows else 1
    # Decode graphs reserve a wider table than eager requests. Use the same
    # QK tiling and FP32 reduction width even when only one page is live.
    group = 4 if total == batch or width > 2 else width
    groups = (min(width, 16) + group - 1) // group
    streaming = total >= 512 and not short_prefix and groups > 1
    cores = min((total + pack - 1) // pack, 24)
    return _paged_gbsa(cores, pack, group, groups, streaming, pool, k_pitch, v_pitch, cu_dtype, scale, num_q_heads)


def paged_gbsa(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seq_lens: Tensor,
    indices: Tensor,
    counts: Tensor,
    scale: float,
) -> Tensor:
    """Apply per-token logical page plans to packed BF16 MiniMax-M3 queries.

    The Q prefix sum includes empty requests. Rows after its final offset and
    rows with no selected keys produce zero. Each request has its own KV length
    and table row. Counted IDs must be ascending, unique logical pages mapped
    to live physical pages. No lengths or page IDs are read back to the host.
    """
    if query.ndim != 3 or query.shape[1] not in (4, 8, 16) or query.shape[2] != 128:
        raise ValueError("Expected TND query [T, H, 128] with H in {4, 8, 16}")
    if key_cache.ndim != 4 or key_cache.shape[1:] != (128, 1, 128):
        raise ValueError("Expected PA_BBND key cache [P, 128, 1, 128]")
    if value_cache.shape != key_cache.shape or block_table.ndim != 2:
        raise ValueError("Expected matching K/V pools and a [B, W] block table")
    if not isinstance(scale, (int, float)):
        raise TypeError("Expected a host scalar attention scale")
    total = query.size(0)
    batch, width = block_table.shape
    pool = key_cache.size(0)
    if query.dtype != torch.bfloat16 or key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise TypeError("Expected bfloat16 query, key and value tensors")
    if key_cache.device != query.device or value_cache.device != query.device:
        raise ValueError("Expected query and KV pools on the same device")
    if not query.is_contiguous():
        raise ValueError("Expected a contiguous TND query")
    if cu_seqlens_q.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 Q offsets")
    cu_dtype = "int64" if cu_seqlens_q.dtype == torch.int64 else "int32"
    for name, tensor, shape, dtype in (
        ("block_table", block_table, (batch, width), torch.int32),
        ("cu_seqlens_q", cu_seqlens_q, (batch + 1,), cu_seqlens_q.dtype),
        ("seq_lens", seq_lens, (batch,), torch.int32),
        ("indices", indices, (1, total, 16), torch.int32),
        ("counts", counts, (1, total), torch.int32),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {name} with shape {shape} and dtype {dtype}")
        if tensor.device != query.device or not tensor.is_contiguous():
            raise ValueError(f"Expected contiguous {name} on the query device")
    if total == 0 or batch == 0:
        return torch.zeros_like(query)
    if not pool or not width:
        raise ValueError("A nonempty batch requires a KV pool and a page table")
    flat_k, k_pitch = page_matrix(key_cache)
    flat_v, v_pitch = page_matrix(value_cache)
    op = _compile(total, batch, width, pool, k_pitch, v_pitch, cu_dtype, scale, query.size(1))
    return op(query, flat_k, flat_v, block_table, cu_seqlens_q, seq_lens, indices, counts)

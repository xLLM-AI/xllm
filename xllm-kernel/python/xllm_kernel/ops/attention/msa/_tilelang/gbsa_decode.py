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

"""Expert split-KV decode. One launch computes page partials and merges the query heads."""

from typing import TYPE_CHECKING

import tilelang
from tilelang import language as T
from tilelang.intrinsics import make_nz_layout, make_zn_layout

if TYPE_CHECKING:
    from tvm.tir import PrimFunc

_EXPERT = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
}


@tilelang.jit(out_idx=[8], workspace_idx=[9, 10, 11, 12, 13], target="ascendc", pass_configs=_EXPERT)
def decode(
    pool: int,
    k_pitch: int,
    v_pitch: int,
    cu_dtype: str,
    scale: float,
    num_q_heads: int = 16,
) -> "PrimFunc":
    batch = T.symbolic("batch")
    table_width = T.symbolic("table_width")
    k_rows = (pool - 1) * k_pitch + 128
    v_rows = (pool - 1) * v_pitch + 128
    dtype = "bfloat16"
    fp32 = "float32"

    @T.prim_func
    def main(
        query: T.Tensor([1, num_q_heads, 128], dtype),  # type: ignore
        flat_k: T.Tensor([k_rows, 128], dtype),  # type: ignore
        flat_v: T.Tensor([v_rows, 128], dtype),  # type: ignore
        block_table: T.Tensor([batch, table_width], "int32"),  # type: ignore
        cu_seqlens_q: T.Tensor([batch + 1], cu_dtype),  # type: ignore
        seq_lens: T.Tensor([batch], "int32"),  # type: ignore
        indices: T.Tensor([1, 1, 16], "int32"),  # type: ignore
        counts: T.Tensor([1, 1], "int32"),  # type: ignore
        output: T.Tensor([1, num_q_heads, 128], dtype),  # type: ignore
        workspace_qk: T.Tensor([16, 16, 128], fp32),  # type: ignore
        workspace_p: T.Tensor([16, 16, 128], dtype),  # type: ignore
        workspace_pv: T.Tensor([16, 16, 128], fp32),  # type: ignore
        workspace_max: T.Tensor([16, 16, 8], fp32),  # type: ignore
        workspace_sum: T.Tensor([16, 16, 8], fp32),  # type: ignore
    ):
        with T.Kernel(16, is_npu=True) as (cid, vid):
            # Stride selects the physical page. Each transfer stays inside that page.
            keys = T.decl_buffer([pool, 128, 128], dtype, data=flat_k.data, strides=[k_pitch * 128, 128, 1])
            values = T.decl_buffer([pool, 128, 128], dtype, data=flat_v.data, strides=[v_pitch * 128, 128, 1])
            # The second phase gathers one head from all pages by 2D DMA.
            pv_rows = T.decl_buffer([16, 2048], fp32, data=workspace_pv.data, scope="global")
            max_rows = T.decl_buffer([16, 128], fp32, data=workspace_max.data, scope="global")
            sum_rows = T.decl_buffer([16, 128], fp32, data=workspace_sum.data, scope="global")

            q_l1 = T.alloc_L1([16, 128], dtype)
            k_l1 = T.alloc_L1([128, 128], dtype)
            p_l1 = T.alloc_L1([16, 128], dtype)
            v_l1 = T.alloc_L1([128, 128], dtype)
            T.annotate_layout(
                {
                    q_l1: make_zn_layout(q_l1),
                    k_l1: make_nz_layout(k_l1),
                    p_l1: make_zn_layout(p_l1),
                    v_l1: make_zn_layout(v_l1),
                }
            )
            a = T.alloc_L0A([16, 128], dtype)
            b = T.alloc_L0B([128, 128], dtype)
            product = T.alloc_L0C([16, 128], fp32)

            scores = T.alloc_ub([8, 128], fp32)
            scratch = T.alloc_ub([8, 128], fp32)
            prob = T.alloc_ub([8, 128], dtype)
            positions = T.alloc_ub([1, 128], fp32)
            mask = T.alloc_ub([128], "uint8")
            page_max = T.alloc_ub([8, 1], fp32)
            page_sum = T.alloc_ub([8, 1], fp32)
            packed_max = T.alloc_ub([8, 8], fp32)
            packed_sum = T.alloc_ub([8, 8], fp32)

            maxima = T.alloc_ub([16, 8], fp32)
            sums = T.alloc_ub([16, 8], fp32)
            correction = T.alloc_ub([16, 8], fp32)
            reduced = T.alloc_ub([1, 8], fp32)
            weights = T.alloc_ub([16, 1], fp32)
            wide = T.alloc_ub([16, 64], fp32)
            partials = T.alloc_ub([16, 64], fp32)
            merged = T.alloc_ub([1, 64], fp32)
            result = T.alloc_ub([1, 64], dtype)

            # The only stored row may follow zero-length requests or be padding.
            request = T.alloc_var("int32", init=0)
            while request < batch - 1 and T.cast(cu_seqlens_q[request + 1], "int32") == 0:
                request = request + 1
            end = seq_lens[request]
            pages = T.min(table_width, T.ceildiv(end, 128))
            has_keys = (
                (T.cast(cu_seqlens_q[request + 1], "int32") == 1)
                and (counts[0, 0] > 0)
                and (indices[0, 0, 0] >= 0)
                and (indices[0, 0, 0] < pages)
            )
            logical = indices[0, 0, cid]
            active = has_keys and (cid < counts[0, 0]) and (logical >= 0) and (logical < pages)
            with T.Scope("C"):
                if active:
                    physical = block_table[request, logical]
                    # Zero the unwritten part of the page before PV. A masked
                    # probability alone does not suppress NaNs in an unused value.
                    rows = T.min(128, end - logical * 128)
                    T.copy(keys[T.cast(physical, "int64"), :rows, :], k_l1)
                    # A partial Q copy clears dummy head rows inside L1.
                    T.copy(query[0, :num_q_heads, :], q_l1)
                    T.set_flag("MTE2", "MTE1", 0)
                    T.copy(values[T.cast(physical, "int64"), :rows, :], v_l1)
                    T.wait_flag("MTE2", "MTE1", 0)
                    T.copy(q_l1, a)
                    T.copy(k_l1, b, transpose=True)
                    T.set_flag("MTE1", "M", 0)
                    T.wait_flag("MTE1", "M", 0)
                    T.mma(a, b, product, init=True)
                    T.set_flag("M", "FIX", 0)
                    T.wait_flag("M", "FIX", 0)
                    T.copy(product, workspace_qk[cid, :, :])
                    T.set_cross_flag("FIX", 0)

                    T.wait_cross_flag(1)
                    T.copy(workspace_p[cid, :, :], p_l1)
                    T.set_flag("MTE2", "MTE1", 0)
                    T.wait_flag("MTE2", "MTE1", 0)
                    T.copy(p_l1, a)
                    T.copy(v_l1, b)
                    T.set_flag("MTE1", "M", 0)
                    T.wait_flag("MTE1", "M", 0)
                    T.mma(a, b, product, init=True)
                    T.set_flag("M", "FIX", 0)
                    T.wait_flag("M", "FIX", 0)
                    T.copy(product, workspace_pv[cid, :, :])
                    T.set_cross_flag("FIX", 2)
                T.barrier_all()
                T.sync_all()

            with T.Scope("V"):
                h = vid * 8
                if active:
                    valid = end - logical * 128
                    T.wait_cross_flag(0)
                    T.copy(workspace_qk[cid, h : h + 8, :], scores)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    T.tile.mul(scores, scores, scale)
                    T.pipe_barrier("V")
                    if valid < 128:
                        T.tile.createvecindex(positions, 0.0)
                        T.pipe_barrier("V")
                        T.tile.broadcast(scratch, positions)
                        T.pipe_barrier("V")
                        T.tile.compare(mask, scratch, T.float32(valid), "LT")
                        T.pipe_barrier("V")
                        T.tile.select(scores, mask, scores, -T.infinity(fp32), "VSEL_TENSOR_SCALAR_MODE")
                        T.pipe_barrier("V")
                    T.reduce_max(scores, page_max, dim=-1)
                    T.pipe_barrier("V")
                    T.tile.broadcast(scratch, page_max)
                    T.pipe_barrier("V")
                    T.tile.sub(scores, scores, scratch)
                    T.pipe_barrier("V")
                    T.tile.exp(scores, scores)
                    T.pipe_barrier("V")
                    # Match A3 GBSA even for one page. Round only the PV operand.
                    # The FP32 denominator is applied when merging the partials.
                    T.tile.cast(prob, scores, "CAST_RINT", 1024)
                    T.set_flag("V", "MTE3", 0)
                    T.wait_flag("V", "MTE3", 0)
                    T.copy(prob, workspace_p[cid, h : h + 8, :])
                    T.set_cross_flag("MTE3", 1)
                    T.reduce_sum(scores, page_sum, dim=-1)
                    T.pipe_barrier("V")
                    # Each replicated statistic is one aligned 32-byte record.
                    T.tile.broadcast(packed_max, page_max)
                    T.tile.broadcast(packed_sum, page_sum)
                    T.wait_cross_flag(2)
                else:
                    # All slots participate in the global merge, including the padding.
                    T.tile.fill(packed_max, -T.infinity(fp32))
                    T.tile.fill(packed_sum, 0.0)
                    T.tile.fill(scratch, 0.0)
                    T.set_flag("V", "MTE3", 0)
                    T.wait_flag("V", "MTE3", 0)
                    T.copy(scratch, workspace_pv[cid, h : h + 8, :])
                T.set_flag("V", "MTE3", 0)
                T.wait_flag("V", "MTE3", 0)
                T.copy(packed_max, workspace_max[cid, h : h + 8, :])
                T.copy(packed_sum, workspace_sum[cid, h : h + 8, :])
                T.barrier_all()
                T.sync_all()

                # After the global sync, each active core merges one real head.
                # The page stage used all 16 page slots, independent of the head count.
                if cid < num_q_heads:
                    col = cid * 128 + vid * 64
                    if has_keys:
                        T.copy(max_rows[:, cid * 8 : cid * 8 + 8], maxima)
                        T.copy(sum_rows[:, cid * 8 : cid * 8 + 8], sums)
                        T.set_flag("MTE2", "V", 0)
                        T.copy(pv_rows[:, col : col + 64], partials)
                        T.set_flag("MTE2", "V", 1)
                        T.wait_flag("MTE2", "V", 0)
                        T.reduce_max(maxima, reduced, dim=0)
                        T.pipe_barrier("V")
                        T.tile.broadcast(correction, reduced)
                        T.pipe_barrier("V")
                        T.tile.sub(correction, maxima, correction)
                        T.pipe_barrier("V")
                        T.tile.exp(correction, correction)
                        T.pipe_barrier("V")
                        T.tile.mul(sums, sums, correction)
                        T.pipe_barrier("V")
                        T.reduce_sum(sums, reduced, dim=0)
                        T.pipe_barrier("V")
                        T.tile.broadcast(sums, reduced)
                        T.pipe_barrier("V")
                        T.tile.div(correction, correction, sums)
                        T.pipe_barrier("V")
                        T.reduce_max(correction, weights, dim=-1)
                        T.pipe_barrier("V")
                        T.tile.broadcast(wide, weights)
                        T.pipe_barrier("V")
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.mul(partials, partials, wide)
                        T.pipe_barrier("V")
                        T.reduce_sum(partials, merged, dim=0)
                    else:
                        T.tile.fill(merged, 0.0)
                    T.pipe_barrier("V")
                    T.tile.cast(result, merged, "CAST_RINT", 64)
                    T.set_flag("V", "MTE3", 0)
                    T.wait_flag("V", "MTE3", 0)
                    T.copy(result, output[0, cid, vid * 64 : vid * 64 + 64])
                T.barrier_all()

    return main

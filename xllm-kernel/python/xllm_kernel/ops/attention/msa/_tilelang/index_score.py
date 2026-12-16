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

"""Expert MiniMax-M3 IndexScore with a causal, mandatory local page on Ascend A3."""

from typing import TYPE_CHECKING

import tilelang
import tilelang.language as T
import torch
from tilelang.intrinsics import make_nz_layout, make_zn_layout
from torch import Tensor

from .index_score_layout import IndexTiles, index_tiles, page_matrix

if TYPE_CHECKING:
    from tilelang.jit import JITKernel
    from tvm.tir import PrimFunc

_EXPERT = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
}


@T.macro
def _write_visible_runs(indices, counts, direct, repeated, run_counts, begin, stop, end, length, width, lane, lanes):
    # A run stays in one request and one absolute KV page, even with K < Q.
    # The AscendC backend uses signed C++ remainders for negative offsets.
    delta = length % 32 - (end - begin) % 32
    shift = T.if_then_else(delta < 0, delta + 32, delta)
    tiles = T.ceildiv(stop - begin + shift, 32)
    for step in T.serial(T.ceildiv(tiles, lanes)):
        offset = (step * lanes + lane) * 32
        lo = begin + T.if_then_else(offset == 0, 0, offset - shift)
        hi = T.min(begin + (offset + 32 - shift), stop)
        if lo < hi:
            visible = T.min(width, T.ceildiv(T.max(0, length - (end - lo) + 1), 128))
            for j in T.serial(16):
                direct[0, j] = T.if_then_else(j < visible, j, -1)
            T.barrier_all()
            T.tile.fill(run_counts, visible)
            T.tile.broadcast(repeated, direct)
            T.barrier_all()
            T.copy(repeated[0 : hi - lo, :], indices[0, lo:hi, :])
            T.copy(run_counts[0 : hi - lo], counts[0, lo:hi])
            T.barrier_all()


@tilelang.jit(out_idx=[5, 6], target="ascendc", pass_configs=_EXPERT)
def _all_visible(cores: int, cache_rows: int, cu_dtype: str) -> "PrimFunc":
    total = T.symbolic("total")
    batch = T.symbolic("batch")
    width = T.symbolic("width")
    # Split on absolute KV positions, so no run crosses a page or request boundary.
    rows = 32

    @T.prim_func
    def main(
        index_query: T.Tensor((total, 1, 128), "bfloat16"),  # type: ignore
        index_cache: T.Tensor((cache_rows, 128), "bfloat16"),  # type: ignore
        block_table: T.Tensor((batch, width), "int32"),  # type: ignore
        cu_seqlens_q: T.Tensor((batch + 1,), cu_dtype),  # type: ignore
        seq_lens: T.Tensor((batch,), "int32"),  # type: ignore
        indices: T.Tensor((1, total, 16), "int32"),  # type: ignore
        counts: T.Tensor((1, total), "int32"),  # type: ignore
    ):
        with T.Kernel(cores, is_npu=True) as (cid, vid):  # noqa: SIM117
            with T.Scope("V"):
                ids = T.alloc_ub((1, 16), "int32")
                repeated = T.alloc_ub((rows, 16), "int32")
                count = T.alloc_ub((rows,), "int32")
                # The extra interval writes empty plans for packed allocation padding.
                for b in T.serial(batch + 1):
                    begin = T.cast(cu_seqlens_q[b], "int32")
                    end = T.if_then_else(b == batch, total, T.cast(cu_seqlens_q[T.min(b + 1, batch)], "int32"))
                    length = T.if_then_else(b == batch, 0, seq_lens[T.min(b, batch - 1)])
                    lane = (cid * 2 + vid + b) % (cores * 2)
                    _write_visible_runs(
                        indices,
                        counts,
                        ids,
                        repeated,
                        count,
                        begin,
                        end,
                        end,
                        length,
                        width,
                        lane,
                        2 * cores,
                    )

    return main


@T.macro
def _reduce_page_panel(stage, page_scores, side, cid, vid, first_in_wave, page, valid):
    # Each AIV reads a contiguous half of each of up to eight staged pages.
    # The DMA sees 8 x 2048 with GM pitch 4096. Reduce sees 128 x 128.
    staged = T.decl_buffer([stage.shape[0], stage.shape[1], 8, 4096], "float32", data=stage.data, scope="global")
    logits = T.alloc_ub((128, 128), "float32")
    blocks = T.decl_buffer((8, 2048), "float32", data=logits.data, scope="shared.ub")
    panel_max = T.alloc_ub((128,), "float32")
    by_page = T.alloc_ub((16, 16), "float16")
    by_query = T.alloc_ub((16, 16), "float16")
    start = first_in_wave + vid * 16
    offset = vid * 2048
    T.copy(staged[side, cid, :valid, offset : offset + 2048], blocks[:valid, :])
    T.tile.fill(by_page[8:16, :], 0.0)
    T.set_flag("MTE2", "V", 0)
    T.wait_flag("MTE2", "V", 0)
    T.reduce_max(logits, panel_max, dim=-1)
    T.set_flag("V", "MTE2", 0)
    T.wait_flag("V", "MTE2", 0)
    T.pipe_barrier("V")
    T.tile.cast(by_page, panel_max, "CAST_RINT", 128)
    T.pipe_barrier("V")
    # The 16x16 hardware transpose leaves each short row in its own 32-byte
    # MTE3 slot. Write only the live columns, preserving neighboring groups.
    T.tile.transpose(by_query, by_page)
    T.set_flag("V", "MTE3", 0)
    T.wait_flag("V", "MTE3", 0)
    T.copy(by_query[:, :valid], page_scores[start : start + 16, page : page + valid])
    T.set_flag("MTE3", "V", 0)
    T.wait_flag("MTE3", "V", 0)


@T.macro
def _reduce_page_rows(
    stage,
    page_scores,
    tile,
    maxima,
    rounded,
    side,
    cid,
    vid,
    first,
    last,
    base,
    kv,
    end,
    page,
    valid,
):
    for j in T.serial(T.ceildiv(last - first, 2)):
        local = j * 2 + vid
        row = first + local
        # Rows before the boundary still own the previous page.
        n = T.min(valid, (kv - (end - row)) // 128 - page)
        if row < last and n > 0:
            T.copy(stage[side, cid, 0:n, local, :], tile[0:n, :])
            T.set_flag("MTE2", "V", 0)
            T.wait_flag("MTE2", "V", 0)
            T.reduce_max(tile, maxima, dim=-1)
            T.set_flag("V", "MTE2", 0)
            T.wait_flag("V", "MTE2", 0)
            T.pipe_barrier("V")
            T.tile.cast(rounded, maxima, "CAST_RINT", maxima.shape[0])
            T.set_flag("V", "MTE3", 0)
            T.wait_flag("V", "MTE3", 0)
            T.copy(rounded[:n], page_scores[row - base, page : page + n])
            T.set_flag("MTE3", "V", 0)
            T.wait_flag("MTE3", "V", 0)


@tilelang.jit(out_idx=[5, 6], workspace_idx=[7, 8], target="ascendc", pass_configs=_EXPERT)
def _paged_topk(
    tiles: IndexTiles, segment: int, panel_prefill: bool, cache_rows: int, pitch: int, cu_dtype: str
) -> "PrimFunc":
    total = T.symbolic("total")
    batch = T.symbolic("batch")
    width = T.symbolic("width")
    cores, group, wave, stride, slots, q_tile = tiles
    pool = (cache_rows - 128) // pitch + 1
    waves = (total + wave - 1) // wave
    stage_rows = min(q_tile, wave)
    rows = 32
    # Reduce only complete 32-byte vectors of FP32 page maxima.
    reduce_rows = max(8, group)
    # Keep 16 historical candidates between segments. At the end, slot 15
    # is reserved for the mandatory page, regardless of its original score.
    # TopK processes the full static buffer even for a shorter live length.
    fresh = segment - 16

    @T.prim_func
    def main(
        index_query: T.Tensor((total, 1, 128), "bfloat16"),  # type: ignore
        index_cache: T.Tensor((cache_rows, 128), "bfloat16"),  # type: ignore
        block_table: T.Tensor((batch, width), "int32"),  # type: ignore
        cu_seqlens_q: T.Tensor((batch + 1,), cu_dtype),  # type: ignore
        seq_lens: T.Tensor((batch,), "int32"),  # type: ignore
        indices: T.Tensor((1, total, 16), "int32"),  # type: ignore
        counts: T.Tensor((1, total), "int32"),  # type: ignore
        stage: T.Tensor((slots, cores, group, stage_rows, 128), "float32"),  # type: ignore
        # Match A3 CANN's FP16 ranking ties after FP32 QK accumulation.
        page_scores: T.Tensor((wave, stride), "float16"),  # type: ignore
    ):
        with T.Kernel(cores, is_npu=True) as (cid, vid):
            # Keep 64-bit physical addressing out of the two DMA extent expressions.
            pages = T.decl_buffer([pool, 128, 128], "bfloat16", data=index_cache.data, strides=[pitch * 128, 128, 1])
            q_l1 = T.alloc_L1((2, q_tile, 128), "bfloat16")
            k_l1 = T.alloc_L1((2, 128, 128), "bfloat16")
            T.annotate_layout({q_l1: make_zn_layout(q_l1), k_l1: make_nz_layout(k_l1)})
            q_l0 = T.alloc_L0A((q_tile, 128), "bfloat16")
            k_l0 = T.alloc_L0B((2, 128, 128), "bfloat16")
            acc = T.alloc_L0C((2, q_tile, 128), "float32")
            tile = T.alloc_ub((reduce_rows, 128), "float32")
            maxima = T.alloc_ub((reduce_rows,), "float32")
            rounded = T.alloc_ub((16,), "float16")
            packed = T.alloc_ub((segment,), "float16")
            scores = T.alloc_ub((segment,), "float32")
            keys = T.alloc_ub((segment,), "float32")
            high = T.alloc_ub((segment,), "float32")
            low = T.alloc_ub((segment,), "float32")
            tied = T.alloc_ub((segment,), "float32")
            mask = T.alloc_ub((32,), "uint8")
            # GatherMask consumes a full 256-byte repeat even for 16 pairs.
            pairs = T.alloc_ub((64,), "float32")
            order = T.alloc_ub((32,), "float32")
            chosen = T.alloc_ub((16,), "float32")
            retained = T.alloc_ub((16,), "float32")
            ids = T.alloc_ub((16,), "int32")
            count = T.alloc_ub((1,), "int32")
            direct = T.alloc_ub((1, 16), "int32")
            repeated = T.alloc_ub((rows, 16), "int32")
            run_counts = T.alloc_ub((rows,), "int32")

            with T.Scope("V"):
                T.tile.arith_progression(low, T.cast(-segment, "float32"), 1.0, segment)
                T.pipe_barrier("V")
                T.tile.mul(low, low, -1.0)
                T.pipe_barrier("V")
                T.tile.add(high, low, T.cast(segment, "float32"))
                T.barrier_all()

            issued = T.alloc_var("int32")
            job_base = T.alloc_var("int32")
            for w in T.serial(waves):
                base = w * wave
                limit = T.alloc_var("int32")
                limit = T.min(base + wave, total)
                buf = T.alloc_var("int32", init=0)
                issued = T.cast(0, "int32")
                job_base = T.cast(0, "int32")
                with T.Scope("C"):
                    # Reserve event 2 for the query held in L0A across the page group.
                    # Each page alternates L1, L0B and the paired MMA/FIX result slot.
                    T.set_flag("M", "MTE1", 2)
                    for slot in T.unroll(2):
                        T.set_flag("MTE1", "MTE2", slot)
                        T.set_flag("M", "MTE1", slot)
                        T.set_flag("FIX", "M", slot)

                for b in T.serial(batch):
                    begin = T.cast(cu_seqlens_q[b], "int32")
                    end = T.cast(cu_seqlens_q[b + 1], "int32")
                    kv = seq_lens[b]
                    # The first 2048 visible tokens require no ranking. Never form
                    # a query tile containing rows from two different requests.
                    # Materialize clipped bounds once. Repeating nested min/max
                    # in DMA ranges makes TIR simplification prohibitively slow.
                    lo = T.alloc_var("int32")
                    hi = T.alloc_var("int32")
                    lo = T.max(T.max(begin, base), end - kv + 2048)
                    hi = T.min(end, limit)
                    if lo < hi:
                        # Tile Q first. Distribute this tile's historical pages by
                        # core without dividing each job by a runtime group count.
                        for qt in T.serial(T.ceildiv(hi - lo, q_tile)):
                            first = T.alloc_var("int32")
                            last = T.alloc_var("int32")
                            history = T.alloc_var("int32")
                            first = lo + qt * q_tile
                            last = T.min(first + q_tile, hi)
                            history = T.min(width - 1, (kv - (end - last) - 1) // 128)
                            groups = T.ceildiv(history, group)
                            # A modulo rewrite can turn (cid + cores - base) % cores
                            # into a negative C++ remainder and index before the table.
                            owner = T.if_then_else(cid < job_base, cid + cores - job_base, cid - job_base)
                            for step in T.serial(T.ceildiv(groups, cores)):
                                page = T.alloc_var("int32")
                                page = (step * cores + owner) * group
                                if page < history:
                                    valid = T.alloc_var("int32")
                                    valid = T.min(group, history - page)
                                    side = issued % slots
                                    with T.Scope("C"):
                                        if slots == 2 and issued >= 2:
                                            T.wait_cross_flag(2 + side)
                                        for i in T.serial(valid):
                                            physical = block_table[b, page + i]
                                            T.wait_flag("MTE1", "MTE2", buf)
                                            if i == 0:
                                                T.copy(index_query[first:last, 0, :], q_l1[buf, :, :])
                                            T.copy(
                                                pages[T.cast(physical, "int64"), :, :],
                                                k_l1[buf, :, :],
                                            )
                                            T.set_flag("MTE2", "MTE1", buf)

                                            T.wait_flag("M", "MTE1", buf)
                                            T.wait_flag("MTE2", "MTE1", buf)
                                            if i == 0:
                                                T.wait_flag("M", "MTE1", 2)
                                                T.copy(q_l1[buf, :, :], q_l0)
                                            T.copy(k_l1[buf, :, :], k_l0[buf, :, :], transpose=True)
                                            T.set_flag("MTE1", "MTE2", buf)
                                            T.set_flag("MTE1", "M", buf)

                                            T.wait_flag("MTE1", "M", buf)
                                            T.wait_flag("FIX", "M", buf)
                                            T.mma(
                                                q_l0,
                                                k_l0[buf, :, :],
                                                acc[buf, :, :],
                                                init=True,
                                            )
                                            T.set_flag("M", "MTE1", buf)
                                            T.set_flag("M", "FIX", buf)

                                            T.wait_flag("M", "FIX", buf)

                                            T.copy(
                                                acc[buf, :, :],
                                                stage[side, cid, i, 0 : last - first, :],
                                            )
                                            T.set_flag("FIX", "M", buf)
                                            buf = 1 - buf

                                        T.set_flag("M", "MTE1", 2)
                                        T.set_cross_flag("FIX", side)
                                    with T.Scope("V"):
                                        T.wait_cross_flag(side)
                                        if panel_prefill:
                                            # A group is shared only when its final page
                                            # is historical even for the earliest row.
                                            shared = (kv - (end - first)) // 128
                                            if last - first == 32 and page + valid <= shared:
                                                _reduce_page_panel(
                                                    stage,
                                                    page_scores,
                                                    side,
                                                    cid,
                                                    vid,
                                                    first - base,
                                                    page,
                                                    valid,
                                                )
                                            else:
                                                _reduce_page_rows(
                                                    stage,
                                                    page_scores,
                                                    tile,
                                                    maxima,
                                                    rounded,
                                                    side,
                                                    cid,
                                                    vid,
                                                    first,
                                                    last,
                                                    base,
                                                    kv,
                                                    end,
                                                    page,
                                                    valid,
                                                )
                                        else:
                                            _reduce_page_rows(
                                                stage,
                                                page_scores,
                                                tile,
                                                maxima,
                                                rounded,
                                                side,
                                                cid,
                                                vid,
                                                first,
                                                last,
                                                base,
                                                kv,
                                                end,
                                                page,
                                                valid,
                                            )
                                        # The second vector lane also releases a one-row job.
                                        if slots == 2:
                                            T.set_cross_flag("V", 2 + side)
                                    issued = issued + 1
                            job_base = (job_base + groups) % cores
                with T.Scope("C"):
                    T.wait_flag("M", "MTE1", 2)
                    for slot in T.unroll(2):
                        T.wait_flag("MTE1", "MTE2", slot)
                        T.wait_flag("M", "MTE1", slot)
                        T.wait_flag("FIX", "M", slot)

                    if slots == 2:
                        if issued > 0:
                            T.wait_cross_flag(2)
                        if issued > 1:
                            T.wait_cross_flag(3)
                    T.sync_all()
                with T.Scope("V"):
                    T.barrier_all()
                    T.sync_all()
                    for request in T.serial(batch + 1):
                        start = T.cast(cu_seqlens_q[request], "int32")
                        end = T.if_then_else(
                            request == batch,
                            total,
                            T.cast(cu_seqlens_q[T.min(request + 1, batch)], "int32"),
                        )
                        length = T.if_then_else(request == batch, 0, seq_lens[T.min(request, batch - 1)])
                        begin = T.alloc_var("int32")
                        stop = T.alloc_var("int32")
                        split = T.alloc_var("int32")
                        begin = T.max(start, base)
                        stop = T.min(end, limit)
                        lane = (cid * 2 + vid + request) % (cores * 2)
                        split = T.max(begin, T.min(stop, end - length + 2048))
                        if begin < split:
                            _write_visible_runs(
                                indices,
                                counts,
                                direct,
                                repeated,
                                run_counts,
                                begin,
                                split,
                                end,
                                length,
                                width,
                                lane,
                                2 * cores,
                            )
                        for step in T.serial(T.ceildiv(T.max(0, stop - split), 2 * cores)):
                            row = split + step * 2 * cores + lane
                            if row < stop:
                                current = T.alloc_var("int32")
                                current = T.min(width - 1, (length - (end - row)) // 128)
                                count[0] = 16
                                for part in T.serial(T.max(1, T.ceildiv(current - 16, fresh))):
                                    offset = part * fresh
                                    size = T.min(segment, current - offset)
                                    if part == 0:
                                        T.copy(page_scores[row - base, :size], packed[:size])
                                        T.barrier_all()
                                        T.tile.cast(scores, packed, "CAST_NONE", size)
                                    else:
                                        T.copy(
                                            page_scores[row - base, offset + 16 : offset + size],
                                            packed[: size - 16],
                                        )
                                        T.barrier_all()
                                        T.tile.cast(scores[16:segment], packed, "CAST_NONE", size - 16)
                                    T.barrier_all()
                                    T.tile.topk(pairs, scores, 16, size)
                                    T.barrier_all()
                                    if current > segment or pairs[28] == pairs[30]:
                                        # Retain 16 between segments and 15 in the final one.
                                        # Strict winners precede ties. Lower slots win
                                        # within each class, preserving logical tie order.
                                        cutoff = T.if_then_else(offset + size < current, 30, 28)
                                        T.tile.fill(keys, pairs[cutoff])
                                        T.barrier_all()
                                        T.tile.compare(mask, scores, keys, "EQ")
                                        T.barrier_all()
                                        T.tile.select(
                                            tied,
                                            mask,
                                            low,
                                            T.cast(-1.0, "float32"),
                                            "VSEL_TENSOR_SCALAR_MODE",
                                        )
                                        T.barrier_all()
                                        T.tile.compare(mask, scores, keys, "GT")
                                        T.barrier_all()
                                        T.tile.select(keys, mask, high, tied, "VSEL_TENSOR_TENSOR_MODE")
                                        T.barrier_all()
                                        T.tile.topk(pairs, keys, 16, size)
                                        T.barrier_all()

                                    if current <= segment:
                                        T.tile.gather_mask(order, pairs, "P1010")
                                        T.barrier_all()
                                        T.tile.mul(order, order, -1.0)
                                        T.barrier_all()
                                    else:
                                        for i in T.serial(16):
                                            slot = T.cast(pairs[2 * i + 1], "int32")
                                            retained[i] = scores[slot]
                                            if part > 0 and slot < 16:
                                                chosen[i] = order[slot]
                                            else:
                                                chosen[i] = T.cast(-slot - offset, "float32")
                                        T.barrier_all()
                                        T.copy(retained, scores[:16])
                                        T.copy(chosen, order[:16])
                                        T.barrier_all()
                                order[15] = T.cast(-current, "float32")
                                T.barrier_all()
                                # Restore ascending logical IDs for the GBSA consumer.
                                T.tile.topk(pairs, order, 16, 16)
                                T.barrier_all()
                                T.tile.gather_mask(order, pairs, "P0101")
                                T.barrier_all()
                                T.tile.mul(order, order, -1.0)
                                T.barrier_all()
                                T.tile.cast(ids, order, "CAST_ROUND", 16)
                                T.barrier_all()
                                T.copy(ids, indices[0, row, :])
                                T.copy(count, counts[0, row : row + 1])
                                T.barrier_all()
                # Every vector reader must finish before any core recycles this wave.
                if w + 1 < waves:
                    with T.Scope("C"):
                        T.sync_all()
                    with T.Scope("V"):
                        T.sync_all()

    return main


def _compile(total: int, batch: int, width: int, cache_rows: int, pitch: int, cu_dtype: str) -> "JITKernel":
    if width <= 16:
        cores = min(16, (total + 31) // 32 + batch - 1)
        return _all_visible(cores, cache_rows, cu_dtype)
    tiles = index_tiles(total, batch, width)
    # Panel reduction requires one full Q tile per core in a single request
    # and room for at least four full groups of historical pages.
    panel_prefill = (
        batch == 1
        and tiles.q_tile == 32
        and tiles.group == 8
        and min(total, tiles.wave) >= tiles.cores * tiles.q_tile
        and width > 4 * tiles.group
    )
    segment = min(256, ((width - 1 + 63) // 64) * 64)
    return _paged_topk(tiles, segment, panel_prefill, cache_rows, pitch, cu_dtype)


def paged_index_score(
    index_query: Tensor,
    index_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seq_lens: Tensor,
) -> tuple[Tensor, Tensor]:
    """Select logical pages from packed M3 requests without reading lengths on the host.

    Offsets are an exclusive prefix sum beginning at zero. KV lengths are per request.
    The scheduler supplies monotonic offsets, valid lengths and mapped live pages.
    Physical page zero is valid. Unused table columns are never dereferenced.
    """
    if index_query.ndim != 3 or index_query.shape[1:] != (1, 128):
        raise ValueError("Expected TND index query [T, 1, 128]")
    if index_cache.ndim != 4 or index_cache.shape[1:] != (128, 1, 128):
        raise ValueError("Expected PA_BBND index cache [P, 128, 1, 128]")
    if block_table.ndim != 2:
        raise ValueError("Expected block table [B, W]")
    total = index_query.size(0)
    batch, width = block_table.shape
    if index_query.dtype != torch.bfloat16 or index_cache.dtype != torch.bfloat16:
        raise TypeError("Expected bfloat16 index query and cache")
    if index_cache.device != index_query.device or not index_query.is_contiguous():
        raise ValueError("Expected contiguous query on the index cache device")
    if cu_seqlens_q.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 cumulative query offsets")
    for name, tensor, shape, dtype in (
        ("block_table", block_table, (batch, width), torch.int32),
        ("cu_seqlens_q", cu_seqlens_q, (batch + 1,), cu_seqlens_q.dtype),
        ("seq_lens", seq_lens, (batch,), torch.int32),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {name} with shape {shape} and dtype {dtype}")
        if tensor.device != index_query.device or not tensor.is_contiguous():
            raise ValueError(f"Expected contiguous {name} on the query device")
    if total == 0 or batch == 0:
        return (
            index_query.new_full((1, total, 16), -1, dtype=torch.int32),
            index_query.new_zeros((1, total), dtype=torch.int32),
        )
    if not index_cache.size(0) or not width:
        raise ValueError("A nonempty batch requires a physical pool and a page table")
    cache, pitch = page_matrix(index_cache)
    cu_dtype = "int32" if cu_seqlens_q.dtype == torch.int32 else "int64"
    op = _compile(total, batch, width, cache.size(0), pitch, cu_dtype)
    return op(index_query, cache, block_table, cu_seqlens_q, seq_lens)

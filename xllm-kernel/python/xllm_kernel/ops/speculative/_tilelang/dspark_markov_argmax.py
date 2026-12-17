# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""BF16 addition and greedy selection for the DSpark Markov head."""

import tilelang.language as T
from tilelang import tvm

MARKOV_ARGMAX_PASS_CONFIGS = {
    "tl.disable_safe_memory_legalize": True,
    "tl.ascend_auto_sync": True,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": False,
    "tl.ascend_auto_cv_combine": False,
}

from xllm_kernel.ops.speculative.dspark_markov import MAX_PARTS, PARTIAL_RECORD_SIZE, VOCAB_TILE


def build_dspark_markov_argmax_partial_kernel(task_count: int) -> tvm.tir.PrimFunc:
    tile_size = VOCAB_TILE

    @T.prim_func
    def dspark_markov_argmax_partial(
        base_handle: T.handle,
        bias_handle: T.handle,
        partial_handle: T.handle,
        batch: T.int32,
        vocab: T.int32,
        base_stride: T.int32,
        bias_stride: T.int32,
    ):
        base = T.match_buffer(base_handle, (T.Select(batch > 0, (batch - 1) * base_stride + vocab, 0),), "bfloat16")
        bias = T.match_buffer(bias_handle, (T.Select(batch > 0, (batch - 1) * bias_stride + vocab, 0),), "bfloat16")
        partial = T.match_buffer(
            partial_handle, (batch * T.ceildiv(vocab, tile_size) * PARTIAL_RECORD_SIZE,), "float32"
        )
        parts = T.ceildiv(vocab, tile_size)
        with T.Kernel(task_count // 2, is_npu=True) as (core, vid), T.Scope("V"):
            task = T.alloc_var("int32", init=0)
            task = T.Cast("int32", core * 2 + vid)
            base_ub = T.alloc_ub((tile_size,), "bfloat16")
            bias_ub = T.alloc_ub((tile_size,), "bfloat16")
            rounded_ub = T.alloc_ub((tile_size,), "bfloat16")
            scores_ub = T.alloc_ub((tile_size,), "float32")
            bias_fp32_ub = T.alloc_ub((tile_size,), "float32")
            indices_ub = T.alloc_ub((tile_size,), "float32")
            candidates_ub = T.alloc_ub((tile_size,), "float32")
            valid_mask = T.alloc_ub((tile_size // 8,), "uint8")
            finite_mask = T.alloc_ub((tile_size // 8,), "uint8")
            winner_mask = T.alloc_ub((tile_size // 8,), "uint8")
            maximum_ub = T.alloc_ub((1,), "float32")
            index_ub = T.alloc_ub((1,), "float32")
            record_ub = T.alloc_ub((PARTIAL_RECORD_SIZE,), "float32")
            winner = T.alloc_var("int32", init=0)
            T.tile.createvecindex(indices_ub, 0)
            T.tile.fill(record_ub, 0)
            for iteration in T.serial(T.ceildiv(batch * parts, task_count)):
                job = iteration * task_count + task
                if job < batch * parts:
                    row = job // parts
                    start = job % parts * tile_size
                    count = T.min(T.int32(tile_size), vocab - start)
                    T.copy(base[row * base_stride + start : row * base_stride + start + count], base_ub)
                    T.copy(bias[row * bias_stride + start : row * bias_stride + start + count], bias_ub)
                    T.tile.cast(scores_ub, base_ub, "CAST_NONE", tile_size)
                    T.tile.cast(bias_fp32_ub, bias_ub, "CAST_NONE", tile_size)
                    T.tile.add(scores_ub, scores_ub, bias_fp32_ub)
                    # Torch's BF16 add rounds before the greedy reduction.
                    T.tile.cast(rounded_ub, scores_ub, "CAST_RINT", tile_size)
                    T.tile.cast(scores_ub, rounded_ub, "CAST_NONE", tile_size)
                    # GM-to-UB copies zero-pad partial tiles. Exclude padding
                    # explicitly, including when every real logit is negative.
                    if count < tile_size:
                        T.tile.compare(valid_mask, indices_ub, T.Cast("float32", count), "LT")
                        T.tile.select(
                            scores_ub, valid_mask, scores_ub, T.float32(float("-inf")), "VSEL_TENSOR_SCALAR_MODE"
                        )
                    # Give NaNs priority over +inf, then break all ties by index.
                    T.tile.compare(finite_mask, scores_ub, scores_ub, "EQ")
                    T.tile.select(
                        bias_fp32_ub, finite_mask, scores_ub, T.float32(float("inf")), "VSEL_TENSOR_SCALAR_MODE"
                    )
                    T.reduce_max(bias_fp32_ub, maximum_ub, dim=0)
                    T.tile.compare(winner_mask, bias_fp32_ub, maximum_ub[0], "EQ")
                    T.tile.add(candidates_ub, indices_ub, T.float32(tile_size))
                    T.tile.select(
                        candidates_ub, winner_mask, candidates_ub, T.float32(2 * tile_size), "VSEL_TENSOR_SCALAR_MODE"
                    )
                    T.tile.select(candidates_ub, finite_mask, candidates_ub, indices_ub, "VSEL_TENSOR_TENSOR_MODE")
                    T.reduce_min(candidates_ub, index_ub, dim=0)
                    winner = T.Cast("int32", index_ub[0])
                    record_ub[0] = scores_ub[winner % tile_size]
                    record_ub[1] = T.Cast("float32", start + winner % tile_size)
                    # One cache-line record per writer keeps partial stores disjoint.
                    T.copy(record_ub, partial[job * PARTIAL_RECORD_SIZE : (job + 1) * PARTIAL_RECORD_SIZE])

    return dspark_markov_argmax_partial


def build_dspark_markov_argmax_finish_kernel(task_count: int) -> tvm.tir.PrimFunc:
    tile_size = MAX_PARTS

    @T.prim_func
    def dspark_markov_argmax_finish(
        partial_handle: T.handle,
        tokens_handle: T.handle,
        proposal_handle: T.handle,
        batch: T.int32,
        parts: T.int32,
        proposal_stride: T.int32,
    ):
        partial = T.match_buffer(partial_handle, (batch * parts * PARTIAL_RECORD_SIZE,), "float32")
        tokens = T.match_buffer(tokens_handle, (T.Select(batch > 0, batch, 0),), "int64")
        proposal = T.match_buffer(
            proposal_handle,
            (T.Select(batch > 0, (batch - 1) * proposal_stride + 1, 0),),
            "int64",
        )
        with T.Kernel(task_count // 2, is_npu=True) as (core, vid), T.Scope("V"):
            task = T.alloc_var("int32", init=0)
            task = T.Cast("int32", core * 2 + vid)
            records_ub = T.alloc_ub((tile_size * PARTIAL_RECORD_SIZE,), "float32")
            scores_ub = T.alloc_ub((tile_size,), "float32")
            indices_ub = T.alloc_ub((tile_size,), "float32")
            candidates_ub = T.alloc_ub((tile_size,), "float32")
            offsets_ub = T.alloc_ub((tile_size,), "uint32")
            offsets_i32_ub = T.alloc_ub((tile_size,), "int32")
            token_ids_ub = T.alloc_ub((tile_size,), "float32")
            token_offsets_ub = T.alloc_ub((tile_size,), "uint32")
            token_offsets_i32_ub = T.alloc_ub((tile_size,), "int32")
            valid_mask = T.alloc_ub((tile_size // 8,), "uint8")
            finite_mask = T.alloc_ub((tile_size // 8,), "uint8")
            winner_mask = T.alloc_ub((tile_size // 8,), "uint8")
            maximum_ub = T.alloc_ub((1,), "float32")
            index_ub = T.alloc_ub((1,), "float32")
            token_ub = T.alloc_ub((8,), "int64")
            winner = T.alloc_var("int32", init=0)
            T.tile.createvecindex(indices_ub, 0)
            T.tile.createvecindex(offsets_i32_ub, 0)
            T.tile.mul(offsets_i32_ub, offsets_i32_ub, PARTIAL_RECORD_SIZE * 4)
            T.reinterpretcast(offsets_ub, offsets_i32_ub, "uint32_t")
            T.tile.add(token_offsets_i32_ub, offsets_i32_ub, 4)
            T.reinterpretcast(token_offsets_ub, token_offsets_i32_ub, "uint32_t")
            for iteration in T.serial(T.ceildiv(batch, task_count)):
                row = iteration * task_count + task
                if row < batch:
                    T.tile.fill(records_ub, 0)
                    T.copy(
                        partial[row * parts * PARTIAL_RECORD_SIZE : (row + 1) * parts * PARTIAL_RECORD_SIZE], records_ub
                    )
                    # Gather infers its output count from the source view.
                    # Byte offsets still address the full interleaved allocation.
                    T.tile.gather(scores_ub, records_ub[:tile_size], offsets_ub, 0)
                    T.tile.gather(token_ids_ub, records_ub[:tile_size], token_offsets_ub, 0)
                    T.tile.compare(valid_mask, indices_ub, T.Cast("float32", parts), "LT")
                    T.tile.select(scores_ub, valid_mask, scores_ub, T.float32(float("-inf")), "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.compare(finite_mask, scores_ub, scores_ub, "EQ")
                    T.tile.select(scores_ub, finite_mask, scores_ub, T.float32(float("inf")), "VSEL_TENSOR_SCALAR_MODE")
                    T.reduce_max(scores_ub, maximum_ub, dim=0)
                    T.tile.compare(winner_mask, scores_ub, maximum_ub[0], "EQ")
                    # Token IDs, rather than partition order, break ties. This
                    # also supports projections that interleave vocabulary tiles.
                    T.tile.add(candidates_ub, token_ids_ub, T.float32(1048576))
                    T.tile.select(
                        candidates_ub, winner_mask, candidates_ub, T.float32(2097152), "VSEL_TENSOR_SCALAR_MODE"
                    )
                    T.tile.select(candidates_ub, finite_mask, candidates_ub, token_ids_ub, "VSEL_TENSOR_TENSOR_MODE")
                    T.tile.select(
                        candidates_ub, valid_mask, candidates_ub, T.float32(2097152), "VSEL_TENSOR_SCALAR_MODE"
                    )
                    T.reduce_min(candidates_ub, index_ub, dim=0)
                    winner = T.Cast("int32", index_ub[0]) % 1048576
                    token_ub[0] = T.Cast("int64", winner)
                    T.copy(token_ub[0:1], tokens[row : row + 1])
                    T.copy(token_ub[0:1], proposal[row * proposal_stride : row * proposal_stride + 1])

    return dspark_markov_argmax_finish

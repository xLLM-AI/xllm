# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["eps", "M", "N", "NUM_ROW_CHUNKS", "NUM_COL_CHUNKS"])
def l2norm_fwd_kernel2_loop(
    X,
    Y,
    eps,
    M,
    N,
    NUM_ROW_CHUNKS,
    NUM_COL_CHUNKS,
    BLOCK_N: tl.constexpr,
    MBLOCK: tl.constexpr,
):
    row_offsets = tl.arange(0, MBLOCK)[:, None]
    col_offsets = tl.arange(0, BLOCK_N)[None, :]
    base_row = tl.program_id(0) * (NUM_ROW_CHUNKS * MBLOCK)

    for row_chunk in tl.range(0, NUM_ROW_CHUNKS):
        row_idx = base_row + row_chunk * MBLOCK + row_offsets
        row_mask = row_idx < M
        square_sum = tl.zeros((MBLOCK, 1), dtype=tl.float32)

        for col_chunk in tl.range(0, NUM_COL_CHUNKS):
            col_idx = col_chunk * BLOCK_N + col_offsets
            mask = row_mask & (col_idx < N)
            xs = tl.load(X + row_idx * N + col_idx, mask=mask, other=0.0).to(tl.float32)
            square_sum += tl.sum(xs * xs, 1)[:, None]

        rsqrt = tl.rsqrt(square_sum + eps)
        for col_chunk in tl.range(0, NUM_COL_CHUNKS):
            col_idx = col_chunk * BLOCK_N + col_offsets
            mask = row_mask & (col_idx < N)
            xs = tl.load(X + row_idx * N + col_idx, mask=mask, other=0.0).to(tl.float32)
            tl.store(Y + row_idx * N + col_idx, xs * rsqrt, mask=mask)

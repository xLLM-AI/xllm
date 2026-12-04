# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

import triton
import triton.language as tl


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
        "HAS_Z": lambda args: args["Z"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    # Continuous row assignment for better memory locality
    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        if HAS_Z:
            Z_base = Z + curr_row * stride_z_row + group * N
        if not IS_RMS_NORM:
            Mean_base = Mean + curr_row + group * M
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        if not IS_RMS_NORM:
            mean = tl.sum(x, axis=0) / N
            tl.store(Mean_base, mean)
            xbar = tl.where(mask, x - mean, 0.0)
            var = tl.sum(xbar * xbar, axis=0) / N
        else:
            xbar = tl.where(mask, x, 0.0)
            var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd_base, rstd)

        x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
        "HAS_Z": lambda args: args["Z"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    # Continuous row assignment for better memory locality
    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        if HAS_Z:
            Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
        "HAS_Z": lambda args: args["Z"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_bf16(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        if HAS_Z:
            Z_base = Z + curr_row * stride_z_row + group * N
        Mean_base = Mean + curr_row + group * M
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean = tl.sum(x, axis=0) / N
        tl.store(Mean_base, mean)
        xbar = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd_base, rstd)

        x_hat = (x - mean) * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
        "HAS_Z": lambda args: args["Z"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        if HAS_Z:
            Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_z(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        if not IS_RMS_NORM:
            Mean_base = Mean + curr_row + group * M
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        if not IS_RMS_NORM:
            mean = tl.sum(x, axis=0) / N
            tl.store(Mean_base, mean)
            xbar = tl.where(mask, x - mean, 0.0)
            var = tl.sum(xbar * xbar, axis=0) / N
        else:
            xbar = tl.where(mask, x, 0.0)
            var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd_base, rstd)

        x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_z(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_bf16_z(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Mean_base = Mean + curr_row + group * M
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean = tl.sum(x, axis=0) / N
        tl.store(Mean_base, mean)
        xbar = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd_base, rstd)

        x_hat = (x - mean) * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16_z(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    HAS_BIAS: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    B_base = B + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b
        tl.store(Y_base + cols, y, mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_nobias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w
        tl.store(Y_base + cols, y, mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16_bias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    B_base = B + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16_nobias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_z_bias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    B_base = B + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_z_nobias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16_z_bias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    B_base = B + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w + b
        if NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16_z_nobias(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        # Z reuse: load z early, compute gate, overlap with x*x reduction
        z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
        gate = z * tl.sigmoid(z)
        if not NORM_BEFORE_GATE:
            x *= gate
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w
        if NORM_BEFORE_GATE:
            y *= gate
        tl.store(Y_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["M", "N", "eps", "N_CORES"])
def layer_norm_fwd_kernel_fast_rms_bf16_z_nobias_nomask(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    N_CORES,
    NORM_BEFORE_GATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    if row < remain:
        start_row = row * n_iters
    else:
        start_row = remain * (base_iters + 1) + (row - remain) * base_iters

    cols = tl.arange(0, BLOCK_N)

    W_base = W + group * N
    w = tl.load(W_base + cols).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = start_row + i
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        Z_base = Z + curr_row * stride_z_row + group * N
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols).to(tl.float32)
        # Z reuse: load z early, compute gate, overlap with x*x reduction
        z = tl.load(Z_base + cols).to(tl.float32)
        gate = z * tl.sigmoid(z)
        if not NORM_BEFORE_GATE:
            x *= gate
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = 1 / tl.sqrt(mean_sq + eps)
        tl.store(Rstd_base, rstd)

        x_hat = x * rstd
        y = x_hat * w
        if NORM_BEFORE_GATE:
            y *= gate
        tl.store(Y_base + cols, y.to(tl.bfloat16))


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
        "HAS_Z": lambda args: args["Z"] is not None,
    }
)
@triton.jit(do_not_specialize=["M", "N", "eps"])
def layer_norm_fwd_kernel(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    N_CORES: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)

    BLOCK_ROWS = M if M < N_CORES else N_CORES
    base_iters = M // BLOCK_ROWS
    remain = M % BLOCK_ROWS
    n_iters = base_iters
    if row < remain:
        n_iters = n_iters + 1

    # Interleaved row assignment (original logic)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    W_base = W + group * N
    w = tl.load(W_base + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        B_base = B + group * N
        b = tl.load(B_base + cols, mask=mask).to(tl.float32)

    for i in tl.range(n_iters):
        curr_row = i * BLOCK_ROWS + row
        X_base = X + curr_row * stride_x_row + group * N
        Y_base = Y + curr_row * stride_y_row + group * N
        if HAS_Z:
            Z_base = Z + curr_row * stride_z_row + group * N
        if not IS_RMS_NORM:
            Mean_base = Mean + curr_row + group * M
        Rstd_base = Rstd + curr_row + group * M

        x = tl.load(X_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_Z and not NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            x *= z * tl.sigmoid(z)
        if not IS_RMS_NORM:
            mean = tl.sum(x, axis=0) / N
            tl.store(Mean_base, mean)
            xbar = tl.where(mask, x - mean, 0.0)
            var = tl.sum(xbar * xbar, axis=0) / N
        else:
            xbar = tl.where(mask, x, 0.0)
            var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1 / tl.sqrt(var + eps)
        tl.store(Rstd_base, rstd)

        x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
        y = x_hat * w + b if HAS_BIAS else x_hat * w
        if HAS_Z and NORM_BEFORE_GATE:
            z = tl.load(Z_base + cols, mask=mask).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(Y_base + cols, y, mask=mask)

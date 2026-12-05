# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Compile native adapter specializations without allocating tensors or launching kernels."""

import argparse

import causal_conv1d_update
import causal_conv1d_update_v2
import fused_gdn_gating
import fused_qkvzba_split_reshape
import fused_recurrent_gated_delta_rule
import fused_sigmoid_gating_delta_rule_update
import l2norm
import layernorm_fwd
import rope_inplace
import split_rmsnorm_rope
import triton
from chunk_gated_delta_rule import chunk_delta_h, chunk_o, chunk_scaled_dot_kkt, cumsum, solve_tril, wy_fast
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime import JITFunction
from triton.runtime.autotuner import Heuristics

from scripts.logger import logger


def _compile_kernel(
    kernel: JITFunction | Heuristics,
    signature: str,
    constants: dict[str, int | float | bool | None],
    target: GPUTarget,
    **options: int | bool,
) -> None:
    # Heuristics normally infer these constants from tensors at launch time.
    # Native launchers have a fixed ABI, so every specialization is explicit.
    while not isinstance(kernel, JITFunction):
        kernel = kernel.fn
    names = [name for name in kernel.arg_names if name not in constants]
    types = signature.split(",")
    if len(names) != len(types):
        raise ValueError(f"{kernel.__name__}: expected types for {names}, got {types}")
    logger.info("Compiling native Triton kernel: %s", kernel.__name__)
    triton.compile(
        ASTSource(kernel, dict(zip(names, types)), constants),
        target=target,
        options=options,
    )


def _compile_kernels(target: GPUTarget) -> None:
    _compile_kernel(
        l2norm.l2norm_fwd_kernel2_loop,
        "*bf16,*bf16,fp32,i32,i32,i32,i32",
        {"BLOCK_N": 128, "MBLOCK": 69},
        target,
    )
    _compile_kernel(
        rope_inplace.rope_inplace_kernel,
        "*bf16,*bf16,*bf16,i32,i32,i32",
        {"hidden_size": 512, "rope_dim": 64},
        target,
    )
    _compile_kernel(
        fused_gdn_gating.fused_gdn_gating_decode_kernel,
        "*fp32,*bf16,*fp32,*bf16,*bf16,*fp32,i32",
        {"seq_len": 1, "beta": 1.0, "threshold": 20.0, "BLK_HEADS": 8},
        target,
    )
    for ratio in (1, 2, 3, 4):
        _compile_kernel(
            getattr(fused_qkvzba_split_reshape, f"fused_qkvzba_split_reshape_cat_gqa_r{ratio}_kernel"),
            ",".join(["*bf16"] * 6 + ["i32"] * 9),
            {"HEAD_QK": 128, "HEAD_V": 128, "ROWS_PER_ITER": 1},
            target,
        )
    _compile_kernel(
        causal_conv1d_update._causal_conv1d_update_qwen_decode_kernel,
        "*bf16,*bf16,*bf16,*i32,*bf16,i32,i32,i32",
        {"BLOCK_D": 256, "SILU_ACTIVATION": True, "IS_CONTINUOUS_BATCHING": True, "USE_PAD_SLOT": True},
        target,
    )
    _compile_kernel(
        causal_conv1d_update_v2._causal_conv1d_update_kernel_npu_tiled_v2,
        ",".join(["*bf16"] * 4 + ["*i32"] * 5 + ["*bf16"] + ["i32"] * 14),
        {
            "stride_x_dim": 1,
            "stride_w_dim": 1,
            "stride_conv_state_dim": 1,
            "stride_o_dim": 1,
            "BLOCK_N": 256,
            "B_TILE": 1,
            "T_CHUNK": 16,
        },
        target,
    )
    recurrent_constants = {
        "B": 1,
        "K": 128,
        "V": 128,
        "BK": 128,
        "BV": 64,
        "IS_BETA_HEADWISE": False,
        "USE_QK_L2NORM_IN_KERNEL": True,
        "IS_KDA": False,
    }
    _compile_kernel(
        fused_recurrent_gated_delta_rule.fused_recurrent_gated_delta_rule_fwd_kernel,
        ",".join(["*bf16"] * 3 + ["*fp32", "*bf16", "*bf16", "*fp32", "*fp32", "*i64", "*i32", "fp32"] + ["i64"] * 6),
        {
            **recurrent_constants,
            "num_accepted_tokens": None,
            "stride_indices_seq": 1,
            "stride_indices_tok": 1,
            "USE_INITIAL_STATE": True,
            "INPLACE_FINAL_STATE": True,
            "IS_VARLEN": True,
            "IS_CONTINUOUS_BATCHING": True,
            "IS_SPEC_DECODING": False,
        },
        target,
    )
    _compile_kernel(
        fused_recurrent_gated_delta_rule.fused_recurrent_gated_delta_rule_spec_fwd_kernel,
        ",".join(
            ["*bf16"] * 3
            + ["*fp32", "*bf16", "*bf16", "*fp32", "*fp32"]
            + ["*i64", "*i32", "*i32"]
            + ["fp32"]
            + ["i64"] * 8
        ),
        recurrent_constants,
        target,
        multibuffer=False,
    )
    _compile_kernel(
        fused_sigmoid_gating_delta_rule_update.fused_sigmoid_gating_delta_rule_update_kernel,
        "*fp32,*bf16,*fp32,fp32,fp32,*bf16,*bf16,*bf16,*bf16,*bf16,*fp32,*i32,*i32,fp32,i64,i64,i64,i64",
        {"K": 128, "V": 128, "BK": 128, "BV": 64, "USE_QK_L2NORM_IN_KERNEL": True},
        target,
        num_warps=1,
        num_stages=3,
    )
    _compile_layer_norm(target)
    for q_hidden, kv_hidden in (
        (128, 128),
        (256, 128),
        (512, 128),
        (512, 256),
        (1024, 128),
        (1024, 256),
        (1024, 512),
        (2048, 256),
        (2048, 512),
        (2048, 1024),
        (4096, 512),
        (4096, 1024),
        (8192, 1024),
    ):
        _compile_kernel(
            split_rmsnorm_rope.split_rmsnorm_rope_kernel,
            ",".join(["*bf16"] * 10 + ["i32"]),
            {
                "q_hidden_size": q_hidden,
                "kv_hidden_size": kv_hidden,
                "total_hidden_size": q_hidden + 2 * kv_hidden,
                "eps": 1e-6,
                "Q_BLOCK_SIZE": q_hidden // kv_hidden * 128,
                "KV_BLOCK_SIZE": 128,
                "BIAS": False,
                "HEAD_DIM": 128,
                "HALF_HEAD_DIM": 64,
            },
            target,
        )
    # Ascend950's solve_tril lowering hits a SubViewOp assertion. The legacy
    # test builder skipped these kernels there; model paths use mega_gdn.
    if str(target.arch).upper().startswith("ASCEND950"):
        logger.info("Skipping unsupported legacy chunk kernels on %s", target.arch)
    else:
        _compile_chunk_gated_delta_rule(target)


def _compile_layer_norm(target: GPUTarget) -> None:
    variants = (
        "fast",
        "fast_bf16",
        "fast_z",
        "fast_bf16_z",
        "fast_rms_bias",
        "fast_rms_nobias",
        "fast_rms_bf16_bias",
        "fast_rms_bf16_nobias",
        "fast_rms_z_bias",
        "fast_rms_z_nobias",
        "fast_rms_bf16_z_bias",
        "fast_rms_bf16_z_nobias",
        "fast_rms_bf16_z_nobias_nomask",
    )
    for variant in variants:
        kernel = getattr(layernorm_fwd, f"layer_norm_fwd_kernel_{variant}")
        rms, has_z, has_bias = "rms" in variant, "_z" in variant, "nobias" not in variant
        dtype = "*bf16" if "bf16" in variant else "*fp32"
        constants = {"NORM_BEFORE_GATE": True, "BLOCK_N": 128}
        signature = dict.fromkeys(("X", "Y", "W", "B", "Z"), dtype)
        signature.update(Mean="*fp32", Rstd="*fp32")
        if rms:
            constants["Mean"] = None
        if not has_z:
            constants["Z"] = None
        if not has_bias:
            constants["B"] = None
        fn = kernel
        while not isinstance(fn, JITFunction):
            fn = fn.fn
        for name, value in (("HAS_BIAS", has_bias), ("HAS_Z", has_z), ("IS_RMS_NORM", rms)):
            if name in fn.arg_names:
                constants[name] = value
        signature.update(dict.fromkeys(("stride_x_row", "stride_y_row", "stride_z_row", "M", "N", "N_CORES"), "i32"))
        signature["eps"] = "fp32"
        _compile_kernel(
            kernel, ",".join(signature[name] for name in fn.arg_names if name not in constants), constants, target
        )


def _compile_chunk_gated_delta_rule(target: GPUTarget) -> None:
    _compile_kernel(
        cumsum.chunk_local_cumsum_scalar_kernel,
        "*fp32,*fp32,*i32,*i32,i32,i32",
        {
            "scale": None,
            "B": 1,
            "BLOCK_H": 64,
            "BLOCK_T": 512,
            "REVERSE": False,
            "HAS_SCALE": False,
            "IS_VARLEN": True,
            "HEAD_FIRST": False,
            "CHUNK_SIZE": 64,
        },
        target,
        num_warps=8,
        num_stages=3,
    )
    _compile_kernel(
        chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel,
        "*bf16,*bf16,*fp32,*fp32,*i32,*i32,i32,i32,i32,i32,i32",
        {"BT": 64, "BK": 128, "IS_VARLEN": True, "USE_G": True},
        target,
        num_warps=8,
        num_stages=3,
    )
    _compile_kernel(
        solve_tril.solve_tril_16x16_kernel,
        "*fp32,*fp32,*i32,*i32,i32,i32",
        {"BT": 64, "IS_VARLEN": True, "LARGE_BLOCK_T": 64},
        target,
        num_warps=1,
        num_stages=4,
    )
    _compile_kernel(
        solve_tril.merge_16x16_to_64x64_inverse_kernel,
        "*fp32,*fp32,*bf16,*i32,*i32,i32,i32",
        {"BT": 64, "IS_VARLEN": True},
        target,
        num_warps=4,
        num_stages=3,
    )
    _compile_kernel(
        wy_fast.recompute_w_u_fwd_kernel,
        "*bf16,*bf16,*bf16,*bf16,*bf16,*bf16,*fp32,*i32,*i32,i32,i32,i32,i32,i32",
        {"BT": 64, "BK": 64, "BV": 64, "IS_VARLEN": True},
        target,
        num_warps=4,
        num_stages=3,
    )
    _compile_kernel(
        chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
        "*bf16,*bf16,*bf16,*bf16,*fp32,*bf16,*fp32,*fp32,*i32,*i64,*bf16,i32,i32,i32,i32,i32",
        {
            "BT": 64,
            "USE_G": True,
            "USE_INITIAL_STATE": True,
            "STORE_FINAL_STATE": True,
            "SAVE_NEW_VALUE": True,
            "IS_VARLEN": True,
        },
        target,
        num_warps=4,
        num_stages=2,
    )
    _compile_kernel(
        chunk_o.chunk_fwd_kernel_o,
        "*bf16,*bf16,*bf16,*bf16,*fp32,*bf16,*i32,*i32,fp32,i32,i32,i32,i32,i32",
        {"BT": 64, "BK": 128, "BV": 128, "USE_G": True, "IS_VARLEN": True},
        target,
        num_warps=4,
        num_stages=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    _compile_kernels(GPUTarget("npu", parser.parse_args().target, 0))

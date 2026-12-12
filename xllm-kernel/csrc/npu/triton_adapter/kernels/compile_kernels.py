# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Compile native adapter specializations without allocating tensors or launching kernels."""

import argparse

import fused_qkvzba_split_reshape
import fused_recurrent_gated_delta_rule
import fused_sigmoid_gating_delta_rule_update
import l2norm
import triton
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
    for ratio in (1, 2, 3, 4):
        _compile_kernel(
            getattr(fused_qkvzba_split_reshape, f"fused_qkvzba_split_reshape_cat_gqa_r{ratio}_kernel"),
            ",".join(["*bf16"] * 6 + ["i32"] * 9),
            {"HEAD_QK": 128, "HEAD_V": 128, "ROWS_PER_ITER": 1},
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    _compile_kernels(GPUTarget("npu", parser.parse_args().target, 0))

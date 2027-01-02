# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""TileLang runtime binding for the fused Q/K mRoPE projection."""

from functools import cache
from typing import TYPE_CHECKING

import tilelang
import torch

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if TYPE_CHECKING:
    from tilelang.jit import JITKernel

if current_platform.is_npu():
    from xllm_kernel.ops._tilelang import VECTOR_CORES
    from xllm_kernel.ops.positional_encoding import SPLIT_QKV_RMSNORM_MROPE_CONTRACT
    from xllm_kernel.ops.positional_encoding._tilelang._mrope_geometry import (
        ALL_HEAD_CONFIGS,
        COMPILE_MAX_TOKENS,
        GATHER_PAD_DIM,
        HEAD_SIZE,
        ROPE_DIM,
    )
    from xllm_kernel.ops.positional_encoding._tilelang._mrope_tilelang import (
        KERNEL_PASS_CONFIGS,
        build_split_qkv_rmsnorm_mrope_kernel,
    )

    @cache
    def prepare_mrope(num_q_heads: int, num_kv_heads: int) -> "JITKernel":
        return tilelang.compile(
            build_split_qkv_rmsnorm_mrope_kernel(
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                vec_core_num=VECTOR_CORES,
            ),
            pass_configs=KERNEL_PASS_CONFIGS,
        )

    @register_kernel(
        name="npu.tilelang.split_qkv_rmsnorm_mrope",
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="BF16 Q|G|K|V with 256-wide heads and 64 rotary channels.",
        solution="tilelang",
        binding="python",
        contract=SPLIT_QKV_RMSNORM_MROPE_CONTRACT,
    )
    def _split_qkv_rmsnorm_mrope(
        qkvg: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin: torch.Tensor,
        gather_pattern: torch.Tensor,
        eps: float,
        num_kv_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = qkvg.device
        if (
            device.type != "npu"
            or qkvg.dtype != torch.bfloat16
            or any(
                tensor.device != device or tensor.dtype != torch.bfloat16 for tensor in (q_weight, k_weight, cos_sin)
            )
        ):
            raise ValueError("fused QKV mRoPE requires BF16 tensors on one NPU")
        if (
            gather_pattern.device != device
            or gather_pattern.dtype != torch.uint32
            or gather_pattern.shape != (GATHER_PAD_DIM,)
        ):
            raise ValueError("fused QKV mRoPE requires the 256-entry uint32 gather pattern on the same NPU")
        if qkvg.ndim != 2:
            raise ValueError("fused QKV mRoPE expects a Q|G|K|V matrix")
        num_tokens, width = qkvg.shape
        if not 0 < num_tokens <= COMPILE_MAX_TOKENS or eps <= 0:
            raise ValueError("fused QKV mRoPE requires positive epsilon and a supported token count")
        total_heads, remainder = divmod(width, 2 * HEAD_SIZE)
        num_q_heads = total_heads - num_kv_heads
        if remainder or (num_q_heads, num_kv_heads) not in ALL_HEAD_CONFIGS:
            raise ValueError("fused QKV mRoPE input width does not match its head geometry")
        if (
            q_weight.shape != (HEAD_SIZE,)
            or k_weight.shape != (HEAD_SIZE,)
            or cos_sin.shape != (num_tokens, 3 * ROPE_DIM)
        ):
            raise ValueError("fused QKV mRoPE expects per-head weights and three packed rotary tables")

        with torch.npu.device(device):
            kernel = prepare_mrope(num_q_heads, num_kv_heads)
            q = qkvg.new_empty((num_tokens, num_q_heads, HEAD_SIZE))
            k = qkvg.new_empty((num_tokens, num_kv_heads, HEAD_SIZE))
            v = torch.empty_like(k)
            gate = torch.empty_like(q)
            kernel(
                qkvg.contiguous(),
                q_weight.contiguous(),
                k_weight.contiguous(),
                cos_sin.contiguous(),
                gather_pattern.contiguous(),
                q,
                k,
                v,
                gate,
                num_tokens,
                eps,
            )
        return q, k, v, gate

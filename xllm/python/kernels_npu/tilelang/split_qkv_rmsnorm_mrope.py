#!/usr/bin/env python3

# Copyright 2025-2026 The xLLM Authors.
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

"""Source-tree reference checks and AOT settings for fused mRoPE."""

import tilelang
from xllm_kernel.ops.positional_encoding._tilelang._mrope_geometry import (
    VEC_NUM,
    build_mrope_gather_pattern_merged,
)
from xllm_kernel.ops.positional_encoding._tilelang._mrope_tilelang import (
    KERNEL_PASS_CONFIGS,
    build_split_qkv_rmsnorm_mrope_kernel,
)

from scripts.logger import logger

from .utils import detect_vec_core_num

DEFAULT_DTYPE = "bf16"
MAX_VEC_CORE_NUM = detect_vec_core_num()
NUM_TOKEN_SPECIALIZATIONS = tuple(range(VEC_NUM, MAX_VEC_CORE_NUM + 1, VEC_NUM))
REF_CHECK_NUM_TOKENS = 16
REF_CHECK_EPS = 1e-6
DEFAULT_MROPE_SECTION = (11, 11, 10)
DEFAULT_NUM_Q_HEADS = 16
DEFAULT_NUM_KV_HEADS = 4


def _run_ref_check(
    *,
    num_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: tuple[int, int, int],
    is_interleaved: bool,
) -> None:
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        logger.warning("Skip split_qkv_rmsnorm_mrope reference check: NPU is not available")
        return

    torch.manual_seed(42)
    device = torch.device("npu")
    half_rope_dim = sum(mrope_section)
    rope_dim = 2 * half_rope_dim
    q_width = num_q_heads * head_size
    kv_width = num_kv_heads * head_size
    qkv_stride = q_width * 2 + kv_width * 2

    qkv = torch.randn((num_tokens, qkv_stride), device=device, dtype=torch.bfloat16)
    q_weight = torch.randn((1, head_size), device=device, dtype=torch.bfloat16)
    k_weight = torch.randn((1, head_size), device=device, dtype=torch.bfloat16)
    phase = torch.randn((3, num_tokens, half_rope_dim), device=device)
    cos_sin = torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1).to(torch.bfloat16)

    q_out = torch.empty((num_tokens, q_width), device=device, dtype=torch.bfloat16)
    k_out = torch.empty((num_tokens, kv_width), device=device, dtype=torch.bfloat16)
    v_out = torch.empty((num_tokens, kv_width), device=device, dtype=torch.bfloat16)
    gate_out = torch.empty((num_tokens, q_width), device=device, dtype=torch.bfloat16)

    kernel = tilelang.compile(
        build_split_qkv_rmsnorm_mrope_kernel(
            head_size=head_size,
            rope_dim=rope_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            vec_core_num=MAX_VEC_CORE_NUM,
            max_num_tokens=num_tokens,
        ),
        pass_configs=KERNEL_PASS_CONFIGS,
    )
    cos_sin_reshaped = cos_sin.permute(1, 0, 2).contiguous().view(num_tokens, 3 * rope_dim)
    gather_pat = build_mrope_gather_pattern_merged(
        mrope_section=mrope_section,
        is_interleaved=is_interleaved,
        device=device,
    )
    kernel(
        qkv,
        q_weight,
        k_weight,
        cos_sin_reshaped,
        gather_pat,
        q_out,
        k_out,
        v_out,
        gate_out,
        num_tokens,
        eps,
    )
    torch.npu.synchronize()

    q, gate, k, v = torch.split(qkv, [q_width, q_width, kv_width, kv_width], dim=-1)
    axes = cos_sin.float().view(3, num_tokens, 2, half_rope_dim)
    if is_interleaved:
        rotary_factors = axes[0].clone()
        for axis in (1, 2):
            indices = slice(axis, 3 * mrope_section[axis], 3)
            rotary_factors[..., indices] = axes[axis, ..., indices]
    else:
        rotary_factors = torch.cat(
            [part[i] for i, part in enumerate(torch.split(axes, list(mrope_section), dim=-1))], dim=-1
        )
    cos, sin = rotary_factors.unbind(dim=1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    for x, weight, actual in ((q, q_weight, q_out), (k, k_weight, k_out)):
        x = x.reshape(num_tokens, -1, head_size).float()
        norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight.float()
        first, second = norm[..., :rope_dim].chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, second * cos + first * sin, norm[..., rope_dim:]), dim=-1)
        expected = rotated.reshape_as(actual).bfloat16()
        torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_out, v, rtol=0, atol=0)
    torch.testing.assert_close(gate_out, gate, rtol=0, atol=0)
    il_tag = "interleaved" if is_interleaved else "non-interleaved"
    logger.info(
        "split_qkv_rmsnorm_mrope output matches torch reference for num_tokens=%s, num_q_heads=%s, num_kv_heads=%s, %s",
        num_tokens,
        num_q_heads,
        num_kv_heads,
        il_tag,
    )

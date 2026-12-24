# Copyright 2026 The xLLM Authors.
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

import argparse
from pathlib import Path

import tilelang
from xllm_kernel.ops.positional_encoding._tilelang import _mrope_geometry as mrope_geometry
from xllm_kernel.ops.positional_encoding._tilelang import _mrope_tilelang as packaged_dsl
from xllm_kernel.ops.positional_encoding._tilelang._mrope_geometry import HEAD_SIZE, ROPE_DIM, VEC_NUM

from scripts.logger import logger
from xllm.python.kernels_npu.tilelang import utils as tilelang_utils

from ....common.spec import DispatchField, TilelangKernel, register_kernel

DEPENDENCY_MODULES = (packaged_dsl, tilelang_utils, mrope_geometry)
MAX_VEC_CORE_NUM = tilelang_utils.detect_vec_core_num()
NUM_TOKEN_SPECIALIZATIONS = tuple(range(VEC_NUM, MAX_VEC_CORE_NUM + 1, VEC_NUM))


@register_kernel
class SplitQkvRmsnormMropeKernel(TilelangKernel):
    KERNEL_NAME = "split_qkv_rmsnorm_mrope"
    DISPATCH_SCHEMA = [
        DispatchField("head_size", "int32"),
        DispatchField("rope_dim", "int32"),
        DispatchField("num_tokens", "int32"),
        DispatchField("num_q_heads", "int32"),
        DispatchField("num_kv_heads", "int32"),
        DispatchField("dtype", "dtype"),
    ]
    SPECIALIZATIONS = [
        {
            "variant_key": f"hs{HEAD_SIZE}_rd{ROPE_DIM}_nt{num_tokens}_qh{num_q_heads}_kvh{num_kv_heads}_bf16",
            "head_size": HEAD_SIZE,
            "rope_dim": ROPE_DIM,
            "num_tokens": num_tokens,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "dtype": "bf16",
        }
        for num_tokens in NUM_TOKEN_SPECIALIZATIONS
        for num_q_heads, num_kv_heads in mrope_geometry.ALL_HEAD_CONFIGS
    ]

    @staticmethod
    def generate_source(
        head_size: int,
        rope_dim: int,
        num_tokens: int,
        num_q_heads: int,
        num_kv_heads: int,
        dtype: str,
    ) -> str:
        if (head_size, rope_dim) != (HEAD_SIZE, ROPE_DIM):
            raise ValueError(f"Unsupported mRoPE dimensions: {head_size}, {rope_dim}")
        if min(num_q_heads, num_kv_heads) <= 0:
            raise ValueError("Head counts must be positive")
        if dtype != "bf16":
            raise ValueError(f"split_qkv_rmsnorm_mrope only supports dtype=bf16, got {dtype}")
        if num_tokens not in NUM_TOKEN_SPECIALIZATIONS:
            raise ValueError(f"Unsupported token specialization: {num_tokens}")
        tilelang.disable_cache()
        tilelang_kernel = packaged_dsl.build_split_qkv_rmsnorm_mrope_kernel(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            vec_core_num=MAX_VEC_CORE_NUM,
            max_num_tokens=num_tokens,
        )
        with tilelang.tvm.transform.PassContext(opt_level=3, config=packaged_dsl.KERNEL_PASS_CONFIGS):
            kernel = tilelang.engine.lower(tilelang_kernel)
        return kernel.kernel_source


def _parse_head_config(text: str) -> tuple[int, int]:
    try:
        q, kv = text.split(":")
        heads = int(q), int(kv)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected <num_q_heads>:<num_kv_heads>, got {text!r}") from exc
    if min(heads) <= 0:
        raise argparse.ArgumentTypeError("Head counts must be positive")
    return heads


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TileLang AscendC source for split_qkv_rmsnorm_mrope AOT kernel."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head-size", type=int, default=HEAD_SIZE)
    parser.add_argument("--rope-dim", type=int, default=ROPE_DIM)
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=NUM_TOKEN_SPECIALIZATIONS[-1],
        help=(
            "Launch token specialization bucket used for source generation. "
            f"Supported values: {NUM_TOKEN_SPECIALIZATIONS}"
        ),
    )
    parser.add_argument("--num-q-heads", type=int, default=16)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument(
        "--skip-ref-check",
        action="store_true",
        help="Skip runtime torch-reference check.",
    )
    parser.add_argument(
        "--ref-num-tokens",
        type=int,
        default=16,
        help="Token count used by the optional torch-reference test suite.",
    )
    parser.add_argument(
        "--ref-head-configs",
        type=_parse_head_config,
        nargs="+",
        default=mrope_geometry.ALL_HEAD_CONFIGS,
        help=(
            "Head configurations covered by the optional runtime check. "
            "Each item must use <num_q_heads>:<num_kv_heads>."
        ),
    )
    parser.add_argument(
        "--mrope-section",
        type=int,
        nargs=3,
        default=[11, 11, 10],
        metavar=("T", "H", "W"),
        help="MRoPE section [t h w] used by the optional test.",
    )
    parser.add_argument(
        "--is-interleaved",
        action="store_true",
        default=True,
        help="Use interleaved MRoPE layout (default: True for Qwen3.5).",
    )
    parser.add_argument(
        "--no-interleaved",
        dest="is_interleaved",
        action="store_false",
        help="Use non-interleaved MRoPE layout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    num_tokens = args.ref_num_tokens
    if not args.skip_ref_check:
        if not 0 < num_tokens <= mrope_geometry.COMPILE_MAX_TOKENS:
            raise ValueError(f"Invalid reference token count: {num_tokens}")
        mrope_geometry._validate_mrope_section(args.mrope_section)
    source = SplitQkvRmsnormMropeKernel.generate_source(
        head_size=args.head_size,
        rope_dim=args.rope_dim,
        num_tokens=args.num_tokens,
        num_q_heads=args.num_q_heads,
        num_kv_heads=args.num_kv_heads,
        dtype=args.dtype,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source, encoding="utf-8")

    if args.skip_ref_check:
        return
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        logger.warning("Skip split_qkv_rmsnorm_mrope reference check: NPU is not available")
        return

    device = torch.device("npu")
    mrope_section = args.mrope_section
    gather = mrope_geometry.build_split_qkv_rmsnorm_mrope_gather_pattern(mrope_section, args.is_interleaved, device)
    torch.manual_seed(42)
    phase = torch.randn((3, num_tokens, ROPE_DIM // 2), device=device)
    cos_sin = torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16()
    packed = cos_sin.transpose(0, 1).contiguous().flatten(1)
    axes = cos_sin.float().view(3, num_tokens, 2, -1)
    if args.is_interleaved:
        rotary_axes = axes[0].clone()
        for axis, size in enumerate(mrope_section[1:], 1):
            rotary_axes[..., axis : size * 3 : 3] = axes[axis, ..., axis : size * 3 : 3]
    else:
        rotary_axes = torch.cat([part[i] for i, part in enumerate(torch.split(axes, mrope_section, dim=-1))], dim=-1)
    cos, sin = rotary_axes.chunk(2, dim=1)

    def reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = x.view(num_tokens, -1, HEAD_SIZE).float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + args.eps) * weight.float()
        left, right = x[..., :ROPE_DIM].chunk(2, dim=-1)
        return (
            torch.cat((left * cos - right * sin, right * cos + left * sin, x[..., ROPE_DIM:]), dim=-1)
            .flatten(1)
            .bfloat16()
        )

    for num_q_heads, num_kv_heads in args.ref_head_configs:
        kernel = tilelang.compile(
            packaged_dsl.build_split_qkv_rmsnorm_mrope_kernel(
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                vec_core_num=MAX_VEC_CORE_NUM,
                max_num_tokens=num_tokens,
            ),
            pass_configs=packaged_dsl.KERNEL_PASS_CONFIGS,
        )
        q_width, kv_width = num_q_heads * HEAD_SIZE, num_kv_heads * HEAD_SIZE
        qkv_widths = [q_width, q_width, kv_width, kv_width]
        qkv = torch.randn((num_tokens, sum(qkv_widths)), device=device, dtype=torch.bfloat16)
        q_weight = torch.randn((1, HEAD_SIZE), device=device, dtype=torch.bfloat16)
        k_weight = torch.randn_like(q_weight)
        q, gate, k, v = torch.split(qkv, qkv_widths, dim=-1)
        q_out, gate_out, k_out, v_out = (qkv.new_empty((num_tokens, width)) for width in qkv_widths)
        kernel(qkv, q_weight, k_weight, packed, gather, q_out, k_out, v_out, gate_out, num_tokens, args.eps)
        torch.npu.synchronize()
        torch.testing.assert_close(q_out.float(), reference(q, q_weight).float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k_out.float(), reference(k, k_weight).float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(v_out, v, rtol=0, atol=0)
        torch.testing.assert_close(gate_out, gate, rtol=0, atol=0)


if __name__ == "__main__":
    main()

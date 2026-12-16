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

r"""Profile MLA projections from xllm-kernel and the NPU transpose-BMM operator.

Run from the repository root in an NPU container with the CANN/ATB environment
loaded, matching torch/torch_npu packages, and the standalone xllm-kernel package
installed. The examples below use CANN 9.0 msprof's positional
application syntax. Check the installed ``msprof --help`` for other versions.
Use a free device and a new output directory for each capture.

Capture Q split inputs separately for each implementation::

    ASCEND_RT_VISIBLE_DEVICES=0 msprof --output=./profile_xllm_q_split \
        --task-time=on --ai-core=on --aicpu=on \
        python tests/python/profile_matmul_ein_sum.py \
        --device 0 --implementation xllm --projection q --input-layout q_split \
        --tokens 4 --heads 4 --warmup 30 --iterations 200

    ASCEND_RT_VISIBLE_DEVICES=0 msprof --output=./profile_tbmm_q_split \
        --task-time=on --ai-core=on --aicpu=on \
        python tests/python/profile_matmul_ein_sum.py \
        --device 0 --implementation tbmm --projection q --input-layout q_split \
        --tokens 4 --heads 4 --warmup 30 --iterations 200

For DeepSeek, pass ``--model deepseek --heads 8``. For a V view, use
``--projection v --input-layout v_narrow``. To compare with an earlier
xllm-kernel package, repeat the xllm run with that package installed.

Compare device tasks for each call after warmup, including any Slice before
the matmul. Both contiguous inputs and split/narrow views should issue one
PP kernel on the Ascend C implementation.
"""

from __future__ import annotations

import argparse

import torch
import torch_npu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--implementation", choices=("xllm", "tbmm"), required=True)
    parser.add_argument("--model", choices=("glm", "deepseek"), default="glm")
    parser.add_argument("--projection", choices=("q", "v"), default="v")
    parser.add_argument("--input-layout", choices=("contiguous", "q_split", "v_narrow"), default="contiguous")
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if min(args.tokens, args.heads, args.warmup, args.iterations) <= 0:
        parser.error("tokens, heads, warmup and iterations must be positive")
    if args.input_layout == "q_split" and args.projection != "q":
        parser.error("q_split input layout requires --projection q")
    if args.input_layout == "v_narrow" and args.projection != "v":
        parser.error("v_narrow input layout requires --projection v")

    from xllm_kernel import initialize
    from xllm_kernel.ops.gemm import matmul_ein_sum

    # Register the package OPP before set_device initializes CANN.
    if args.implementation == "xllm":
        initialize(device="npu", operations=("matmul_ein_sum",))
    torch.npu.set_device(args.device)
    q_dim, v_dim = (192, 256) if args.model == "glm" else (128, 128)
    dim, out_dim = (q_dim, 512) if args.projection == "q" else (512, v_dim)
    generator = torch.Generator().manual_seed(20260923)
    input_dim = dim + 64 if args.input_layout == "q_split" else dim
    heads = args.heads * 2 if args.input_layout == "v_narrow" else args.heads
    backing = torch.randn((args.tokens, heads, input_dim), generator=generator, dtype=torch.bfloat16).npu()
    x = backing.narrow(1, heads - args.heads, args.heads)[..., :dim]
    weight = torch.randn((args.heads, dim, out_dim), generator=generator, dtype=torch.bfloat16).npu()
    kernel = matmul_ein_sum if args.implementation == "xllm" else torch_npu.npu_transpose_batchmatmul
    kwargs = {} if args.implementation == "xllm" else {"perm_x1": (1, 0, 2), "perm_x2": (0, 1, 2), "perm_y": (1, 0, 2)}
    with torch.inference_mode():
        for _ in range(args.warmup):
            kernel(x, weight, **kwargs)
        torch.npu.synchronize()
        for _ in range(args.iterations):
            kernel(x, weight, **kwargs)
        torch.npu.synchronize()


if __name__ == "__main__":
    main()

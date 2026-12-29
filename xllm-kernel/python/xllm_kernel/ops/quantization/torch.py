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

"""Ascend A5 MXFP8 operations with E4M3 codes and UE8M0 scales."""

from __future__ import annotations

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import torch_npu

    from xllm_kernel.ops.quantization import MXFP_OPERATIONS

    E8M0 = getattr(torch_npu, "float8_e8m0fnu", None)
    _MX_GROUP_SIZE = 32
    _FRACTAL_NZ = 29

    def format_cast_mxfp8_nz(weight: torch.Tensor) -> torch.Tensor:
        """Keep E4M3 storage when packing a fused expert projection."""
        if torch_npu.get_npu_format(weight) == _FRACTAL_NZ:
            return weight
        return torch_npu.npu_format_cast(weight, _FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn)

    def dynamic_mx_quant(
        value: torch.Tensor,
        *,
        scale_alg: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize activations to MXFP8 (e4m3 + ue8m0 per-32-group scale).

        Args:
            value: Activation tensor whose last dim is a multiple of 32.
            scale_alg: Ascend shared-exponent selection algorithm.

        Returns:
            The e4m3-quantized tensor and the ue8m0 scale as uint8 bytes in the
            ``[..., K/64, 2]`` layout the quant matmuls expect.
        """
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            value, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg, round_mode="rint"
        )
        return quantized, scale.view(torch.uint8)

    def quant_matmul_mx(
        x_quant: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x_scale: torch.Tensor,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Multiply [M, K] by [K, N] using scale bytes in [M, K/64, 2] and [K/64, N, 2]."""
        return torch_npu.npu_quant_matmul(
            x_quant,
            weight,
            scale,
            scale_dtype=E8M0,
            pertoken_scale=x_scale,
            pertoken_scale_dtype=E8M0,
            bias=None,
            output_dtype=torch.bfloat16 if output_dtype is None else output_dtype,
            group_sizes=[1, 1, _MX_GROUP_SIZE],
        )

    def swiglu_mx_quant(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scales = torch_npu.npu_swiglu_mx_quant(
            gate_up,
            activate_left=True,
            dst_type=torch.float8_e4m3fn,
        )
        return codes, scales.view(torch.uint8)

    def grouped_matmul_mx(
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        groups: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        # E4M3 is encoded by the tensors. TorchNPU reserves x_dtype and weight_dtype
        # for packed FP4 and HiFloat8, while UE8M0 scales are stored as bytes.
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            scale=[scale],
            per_token_scale=[activation_scale],
            split_item=2,
            group_type=0,
            group_list=groups,
            group_list_type=0,
            output_dtype=torch.bfloat16,
            per_token_scale_dtype=E8M0,
            scale_dtype=E8M0,
        )[0]

    if current_platform.get_ascend_soc_generation() == "a5" and E8M0 is not None:
        for operation, function in zip(
            MXFP_OPERATIONS, (dynamic_mx_quant, quant_matmul_mx, swiglu_mx_quant, grouped_matmul_mx), strict=True
        ):
            register_kernel(
                name=operation.implementations[0],
                contract=operation.contract,
                platform=PlatformEnum.NPU,
                execution_modes=("eager", "aclgraph"),
                input_domain="Ascend A5 E4M3 values with UE8M0 scales per group of 32.",
                solution="torch",
                binding="torch_npu",
            )(function)

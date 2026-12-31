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

"""Triton normalization and residual kernel registration."""

from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch
    import triton
    import triton.language as tl

    from xllm_kernel.ops.normalization import (
        FUSED_EH_NORM,
        INDEXED_ADALN_CONTRACT,
        INDEXED_GATED_RESIDUAL_CONTRACT,
        RMS_NORM_SIGMOID_GATED,
        WAN_GATED_RESIDUAL_CONTRACT,
        WAN_LAYER_NORM_MODULATION_CONTRACT,
        WAN_RMS_NORM_CONTRACT,
    )
    from xllm_kernel.ops.normalization._triton.eh_norm import fused_eh_norm
    from xllm_kernel.ops.normalization._triton.indexed_adaln import minimax_h3_residual_mean_square, round_to_bf16
    from xllm_kernel.ops.normalization._triton.rms_norm import rms_norm_sigmoid_gated
    from xllm_kernel.ops.normalization._triton.wan_gated_residual import wan_gated_residual
    from xllm_kernel.ops.normalization._triton.wan_layer_norm_modulation import (
        wan_fused_layer_norm,
        wan_layer_norm_modulation,
    )
    from xllm_kernel.ops.normalization._triton.wan_rms_norm import supports_wan_rms_norm_5120, wan_rms_norm_5120

    register_kernel(
        name=FUSED_EH_NORM.implementations[0],
        contract=FUSED_EH_NORM.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Embedding and carried states with identical shape and dtype.",
        solution="triton",
        binding="python",
    )(fused_eh_norm)

    register_kernel(
        name=RMS_NORM_SIGMOID_GATED.implementations[0],
        contract=RMS_NORM_SIGMOID_GATED.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Same-shaped value and sigmoid gate with a last-dimension RMSNorm weight.",
        solution="triton",
        binding="python",
    )(rms_norm_sigmoid_gated)

    register_kernel(
        name="npu.triton.wan_layer_norm_modulation",
        # Keep CANN reduction rounding unless the fused variant is explicitly selected.
        priority=1,
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="BF16 NPU BSH, CANN FP32 non-affine LayerNorm, FP32 B1H scale/shift; unit last strides.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=WAN_LAYER_NORM_MODULATION_CONTRACT,
    )(wan_layer_norm_modulation)

    register_kernel(
        name="npu.triton.wan_fused_layer_norm",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="Wan BF16 NPU BSH, FP32 B1H modulation or FP32 H affine parameters.",
        solution="triton",
        variant="fused",
        binding="python",
        contract=WAN_LAYER_NORM_MODULATION_CONTRACT,
    )(wan_fused_layer_norm)

    register_kernel(
        name="npu.triton.wan_gated_residual",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="BF16 NPU BSH hidden/branch and FP32 B1H gate; unit last strides.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=WAN_GATED_RESIDUAL_CONTRACT,
    )(wan_gated_residual)

    @triton.jit
    def _squares_kernel(
        hidden: tl.tensor,
        squares: tl.tensor,
        width: tl.constexpr,
        block_size: tl.constexpr,
    ) -> None:
        token = tl.program_id(0)
        column = tl.arange(0, block_size)
        valid = column < width
        values = tl.load(hidden + token * width + column, valid, 0).to(tl.float32)
        tl.store(squares + token * width + column, values * values, valid)

    @triton.jit
    def _normalize_kernel(
        hidden: tl.tensor,
        weight: tl.tensor,
        inverse_rms: tl.tensor,
        output: tl.tensor,
        width: tl.constexpr,
        block_size: tl.constexpr,
    ) -> None:
        token = tl.program_id(0)
        column = tl.arange(0, block_size)
        valid = column < width
        values = tl.load(hidden + token * width + column, valid, 0).to(tl.float32)
        weights = tl.load(weight + column, valid, 0).to(tl.float32)
        normalized = values * tl.load(inverse_rms + token)
        weighted = (normalized * weights).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(output + token * width + column, weighted, valid)

    @register_kernel(
        name="npu.triton.wan_rms_norm",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="Contiguous BF16 NPU [1, tokens, width], BF16/FP32 weight; eager-compatible FP32 statistics.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=WAN_RMS_NORM_CONTRACT,
    )
    def wan_rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if (
            hidden.device.type != "npu"
            or hidden.dtype != torch.bfloat16
            or hidden.ndim != 3
            or hidden.shape[0] != 1
            or hidden.numel() == 0
            or not hidden.is_contiguous()
        ):
            raise ValueError("Wan RMSNorm requires nonempty contiguous BF16 NPU [1, tokens, width]")
        _, tokens, width = hidden.shape
        if (
            weight.device != hidden.device
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or weight.shape != (width,)
            or not weight.is_contiguous()
        ):
            raise ValueError("Wan RMSNorm weight must be contiguous BF16 or FP32 [width] on the input device")
        # Wan's shortest attention context has 257 image tokens. CANN selects
        # a different reduction for short inputs, so retain ATen there.
        if width == 5120 and tokens >= 257 and supports_wan_rms_norm_5120(hidden.device):
            return wan_rms_norm_5120(hidden, weight, eps)

        squares = torch.empty_like(hidden, dtype=torch.float32)
        block_size = triton.next_power_of_2(width)
        _squares_kernel[(tokens,)](hidden, squares, width, block_size, num_warps=8, enable_fp_fusion=False)
        inverse_rms = torch.rsqrt(squares.mean(dim=-1, keepdim=True) + eps)
        del squares
        output = torch.empty_like(hidden)
        _normalize_kernel[(tokens,)](
            hidden, weight, inverse_rms, output, width, block_size, num_warps=8, enable_fp_fusion=False
        )
        return output

    @triton.jit
    def _residual_kernel(
        hidden: tl.tensor,
        output: tl.tensor,
        squares: tl.tensor,
        indices: tl.tensor,
        gate: tl.tensor,
        branch: tl.tensor,
        hidden_stride: tl.tensor,
        gate_stride: tl.tensor,
        branch_stride: tl.tensor,
        width: tl.constexpr,
        block_size: tl.constexpr,
    ) -> None:
        token = tl.program_id(0).to(tl.int64)
        column = tl.arange(0, block_size)
        valid = column < width
        values = tl.load(hidden + token * hidden_stride + column, valid, 0).to(tl.float32)
        if gate is not None:
            index = tl.load(indices + token)
            gates = tl.load(gate + index * gate_stride + column, valid, 0).to(tl.float32)
            branches = tl.load(branch + token * branch_stride + column, valid, 0).to(tl.float32)
            values = round_to_bf16(values + round_to_bf16(gates * branches))
            tl.store(output + token * width + column, values, valid)
        if squares is not None:
            tl.store(squares + token * width + column, values * values, valid)

    @triton.jit
    def _adaln_kernel(
        hidden: tl.tensor,
        output: tl.tensor,
        indices: tl.tensor,
        shift: tl.tensor,
        scale: tl.tensor,
        weight: tl.tensor,
        inverse_rms: tl.tensor,
        hidden_stride: tl.tensor,
        shift_stride: tl.tensor,
        scale_stride: tl.tensor,
        width: tl.constexpr,
        block_size: tl.constexpr,
    ) -> None:
        token = tl.program_id(0).to(tl.int64)
        column = tl.arange(0, block_size)
        valid = column < width
        index = tl.load(indices + token)
        values = tl.load(hidden + token * hidden_stride + column, valid, 0).to(tl.float32)
        weights = tl.load(weight + column, valid, 0).to(tl.float32)
        shifts = tl.load(shift + index * shift_stride + column, valid, 0).to(tl.float32)
        scales = tl.load(scale + index * scale_stride + column, valid, 0).to(tl.float32)
        normalized = round_to_bf16((values * tl.load(inverse_rms + token)) * weights)
        result = round_to_bf16(normalized * round_to_bf16(1.0 + scales)) + shifts
        tl.store(output + token * width + column, result, valid)

    def _validate_indexed_inputs(
        hidden: torch.Tensor,
        indices: torch.Tensor,
        gate: torch.Tensor | None,
        branch: torch.Tensor | None,
    ) -> None:
        if (
            hidden.device.type != "npu"
            or hidden.dtype != torch.bfloat16
            or hidden.ndim != 3
            or hidden.shape[0] != 1
            or hidden.numel() == 0
            or hidden.stride(-1) != 1
        ):
            raise ValueError(
                "Indexed normalization requires nonempty BF16 NPU [1, tokens, width] with a unit last stride"
            )
        if (
            indices.device != hidden.device
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.shape != (hidden.shape[1],)
            or not indices.is_contiguous()
        ):
            raise ValueError("Indices must be contiguous int32 or int64 on the same NPU with one index per token")
        if (gate is None) != (branch is None):
            raise ValueError("Gate and branch must be supplied together")
        if gate is not None and branch is not None:
            if (
                gate.ndim != 2
                or gate.shape[0] == 0
                or gate.shape[1] != hidden.shape[2]
                or branch.shape != hidden.shape
                or any(
                    value.device != hidden.device or value.dtype != hidden.dtype or value.stride(-1) != 1
                    for value in (gate, branch)
                )
            ):
                raise ValueError("Gate and branch must match the hidden width, dtype and device")

    def _residual_and_squares(
        hidden: torch.Tensor,
        indices: torch.Tensor,
        *,
        gate: torch.Tensor | None,
        branch: torch.Tensor | None,
        squares: torch.Tensor | None,
    ) -> torch.Tensor:
        _, tokens, width = hidden.shape
        residual = hidden.new_empty(hidden.shape) if gate is not None else hidden
        _residual_kernel[(tokens,)](
            hidden,
            residual,
            squares,
            indices,
            gate,
            branch,
            hidden.stride(1),
            gate.stride(0) if gate is not None else 0,
            branch.stride(1) if branch is not None else 0,
            width,
            triton.next_power_of_2(width),
            num_warps=8,
            enable_fp_fusion=False,
        )
        return residual

    @register_kernel(
        name="npu.triton.indexed_adaln",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="BF16 NPU [1, tokens, width] with indexed shift, scale and optional residual gate.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=INDEXED_ADALN_CONTRACT,
    )
    def indexed_adaln(
        hidden: torch.Tensor,
        indices: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        gate: torch.Tensor | None = None,
        branch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the optional gated update, then normalize and modulate its result."""
        _validate_indexed_inputs(hidden, indices, gate, branch)
        _, tokens, width = hidden.shape
        if (
            shift.ndim != 2
            or shift.shape[0] == 0
            or shift.shape[1] != width
            or scale.shape != shift.shape
            or weight.shape != (width,)
            or any(
                value.device != hidden.device or value.dtype != hidden.dtype or value.stride(-1) != 1
                for value in (shift, scale, weight)
            )
        ):
            raise ValueError("Shift, scale and weight must match the hidden width, dtype and device")
        if (
            width == 5376
            and tokens in (9440, 35072, 37760)
            and torch.npu.get_device_name(hidden.device).startswith("Ascend910B")
        ):
            residual, means = minimax_h3_residual_mean_square(hidden, indices, gate, branch)
        else:
            squares = torch.empty((tokens, width), dtype=torch.float32, device=hidden.device)
            residual = _residual_and_squares(hidden, indices, gate=gate, branch=branch, squares=squares)
            means = squares.mean(dim=-1)
            del squares
        # Keep eager FP32 add and rsqrt. Triton's rsqrt can round differently at BF16 ties.
        inverse_rms = means.add_(eps).rsqrt_()
        modulated = residual.new_empty(residual.shape)
        _adaln_kernel[(tokens,)](
            residual,
            modulated,
            indices,
            shift,
            scale,
            weight,
            inverse_rms,
            residual.stride(1),
            shift.stride(0),
            scale.stride(0),
            width,
            triton.next_power_of_2(width),
            num_warps=8,
            enable_fp_fusion=False,
        )
        return residual, modulated

    @register_kernel(
        name="npu.triton.indexed_gated_residual",
        platform=PlatformEnum.NPU,
        execution_modes=("eager",),
        input_domain="BF16 NPU [1, tokens, width] with a per-token indexed gate.",
        solution="triton",
        variant="jit",
        binding="python",
        contract=INDEXED_GATED_RESIDUAL_CONTRACT,
    )
    def indexed_gated_residual(
        hidden: torch.Tensor,
        indices: torch.Tensor,
        gate: torch.Tensor,
        branch: torch.Tensor,
    ) -> torch.Tensor:
        _validate_indexed_inputs(hidden, indices, gate, branch)
        return _residual_and_squares(hidden, indices, gate=gate, branch=branch, squares=None)

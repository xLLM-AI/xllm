# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""SDK-free normalization contracts and startup-bound public APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract, PreparedKernel

FUSED_ADD_RMS_NORM_CONTRACT = OpContract("fused_add_rms_norm", 1, (), False, "fp32_residual_norm_cast")
FUSED_ADD_GEMMA_RMS_NORM_CONTRACT = OpContract(
    "fused_add_gemma_rms_norm", 1, (), False, "fp32_residual_gemma_norm_cast"
)
RMS_NORM_CAST_CONTRACT = OpContract("rms_norm_cast", 1, (), False, "rms_norm_bf16_and_fp32")
RMS_NORM_GATED_CONTRACT = OpContract("rms_norm_gated", 1, (), False, "fp32_rms_norm_silu_gate")
RMS_NORM_DYNAMIC_QUANT_CONTRACT = OpContract("rms_norm_dynamic_quant", 1, (), False, "rms_norm_per_row_int8_quant")
LAYER_NORM_CONTRACT = OpContract("layer_norm", 1, (), False, "fp32_norm_cast")
RMS_NORM_CONTRACT = OpContract("rms_norm", 1, (), False, "fp32_norm_cast")
WAN_RMS_NORM_CONTRACT = OpContract("wan_rms_norm", 1, (), False, "aten_fp32_mean_rsqrt_bf16_cast")
L2_NORM_CONTRACT = OpContract("l2_norm", 1, (), False, "fp32_sum_squares_eps_rsqrt_cast")
INDEXED_ADALN_CONTRACT = OpContract("indexed_adaln", 1, (), True, "fp32_rms_norm_bf16_stage_rounding")
INDEXED_GATED_RESIDUAL_CONTRACT = OpContract("indexed_gated_residual", 1, (), False, "bf16_mul_then_add")
WAN_LAYER_NORM_MODULATION_CONTRACT = OpContract(
    "wan_layer_norm_modulation", 1, (), False, "fp32_layer_norm_scale_shift_bf16_output"
)
WAN_GATED_RESIDUAL_CONTRACT = OpContract("wan_gated_residual", 1, (), False, "fp32_mul_then_add_bf16_output")

WAN_LAYER_NORM_MODULATION_OPERATION, WAN_GATED_RESIDUAL_OPERATION = (
    Operation(
        contract,
        (
            BackendModule(
                module="xllm_kernel.ops.normalization.triton",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "triton"),
                implementations=implementations,
            ),
        ),
        include_by_default=False,
    )
    for contract, implementations in (
        (
            WAN_LAYER_NORM_MODULATION_CONTRACT,
            ("npu.triton.wan_layer_norm_modulation", "npu.triton.wan_fused_layer_norm"),
        ),
        (WAN_GATED_RESIDUAL_CONTRACT, ("npu.triton.wan_gated_residual",)),
    )
)

L2_NORM_OPERATION = Operation(
    L2_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization._l2_norm_triton",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.l2_norm",),
        ),
    ),
)

INDEXED_ADALN_OPERATION, INDEXED_GATED_RESIDUAL_OPERATION = (
    Operation(
        contract,
        (
            BackendModule(
                module="xllm_kernel.ops.normalization.triton",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "triton"),
                implementations=(f"npu.triton.{contract.operation}",),
            ),
        ),
        include_by_default=False,
    )
    for contract in (INDEXED_ADALN_CONTRACT, INDEXED_GATED_RESIDUAL_CONTRACT)
)

FUSED_ADD_RMS_NORM_OPERATION = Operation(
    FUSED_ADD_RMS_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.fused_add_rms_norm",),
        ),
    ),
)
LAYER_NORM_OPERATION = Operation(
    LAYER_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.layer_norm",),
        ),
    ),
)
GEMMA_RMS_NORM_CONTRACT = OpContract("gemma_rms_norm", 1, (), False, "fp32_offset_gamma_rms_norm_cast")
GEMMA_RMS_NORM_OPERATION = Operation(
    GEMMA_RMS_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.gemma_rms_norm",),
        ),
    ),
)
RMS_NORM_OPERATION = Operation(
    RMS_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.rms_norm",),
        ),
    ),
)

WAN_RMS_NORM_OPERATION = Operation(
    WAN_RMS_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.triton",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.wan_rms_norm",),
        ),
    ),
    include_by_default=False,
)

FUSED_ADD_GEMMA_RMS_NORM_OPERATION = Operation(
    FUSED_ADD_GEMMA_RMS_NORM_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.fused_add_gemma_rms_norm",),
        ),
    ),
)


RMS_NORM_CAST_OPERATION = Operation(
    RMS_NORM_CAST_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.rms_norm_cast",),
        ),
    ),
)

RMS_NORM_GATED_OPERATION = Operation(
    RMS_NORM_GATED_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.rms_norm_gated",),
        ),
    ),
)

RMS_NORM_DYNAMIC_QUANT_OPERATION = Operation(
    RMS_NORM_DYNAMIC_QUANT_CONTRACT,
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.ascendc",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.ascendc.rms_norm_dynamic_quant",),
        ),
    ),
)

FUSED_ADD_RMS_NORM_DYNAMIC_QUANT = Operation(
    OpContract("fused_add_rms_norm_dynamic_quant", 1, (), False, "per_row_int8_quant_residual"),
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.fused_add_rms_norm_dynamic_quant",),
        ),
    ),
    include_by_default=False,
)
TP_ADD_RMS_NORM = Operation(
    OpContract("tp_add_rms_norm", 1, (), False, "fp32_tp_sum_add_rms_norm"),
    (
        BackendModule(
            module="xllm_kernel.ops.normalization.torch",
            platform=PlatformEnum.NPU,
            requires=("torch_npu",),
            implementations=("npu.torch.tp_add_rms_norm",),
        ),
    ),
    include_by_default=False,
)
RMS_NORM_SIGMOID_GATED = Operation(
    OpContract("rms_norm_sigmoid_gated", 1, (), False, "fp32_rms_norm_sigmoid_gate"),
    (
        BackendModule(
            module="xllm_kernel.ops.normalization._triton.rms_norm",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.rms_norm_sigmoid_gated",),
        ),
    ),
    include_by_default=False,
)
FUSED_EH_NORM = Operation(
    OpContract("fused_eh_norm", 1, (), False, "fp32_dual_rms_norm_concat"),
    (
        BackendModule(
            module="xllm_kernel.ops.normalization._triton.eh_norm",
            platform=PlatformEnum.NPU,
            requires=("torch_npu", "triton"),
            implementations=("npu.triton.fused_eh_norm",),
        ),
    ),
    include_by_default=False,
)

OPERATIONS = (
    FUSED_ADD_RMS_NORM_DYNAMIC_QUANT,
    TP_ADD_RMS_NORM,
    RMS_NORM_SIGMOID_GATED,
    FUSED_EH_NORM,
    FUSED_ADD_RMS_NORM_OPERATION,
    FUSED_ADD_GEMMA_RMS_NORM_OPERATION,
    RMS_NORM_GATED_OPERATION,
    RMS_NORM_CAST_OPERATION,
    RMS_NORM_DYNAMIC_QUANT_OPERATION,
    LAYER_NORM_OPERATION,
    RMS_NORM_OPERATION,
    WAN_RMS_NORM_OPERATION,
    GEMMA_RMS_NORM_OPERATION,
    L2_NORM_OPERATION,
    INDEXED_ADALN_OPERATION,
    INDEXED_GATED_RESIDUAL_OPERATION,
    WAN_LAYER_NORM_MODULATION_OPERATION,
    WAN_GATED_RESIDUAL_OPERATION,
)


def l2_norm(input: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize BF16 NPU input over the last dimension without mutation or alias.

    Accepts nonempty tensors of rank >= 1 and arbitrary strides. Returns fresh
    contiguous storage with the input shape/dtype. Reduction and epsilon are
    FP32: x * rsqrt(sum(x*x) + eps), followed by a BF16 cast. The startup-bound
    Triton implementation supports eager execution and ACLGraph capture/replay.
    """
    return L2_NORM_OPERATION.get_prepared().function(input, eps)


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
    """Return the residual and its indexed RMSNorm modulation on NPU.

    Hidden and optional branch are BF16 [1, tokens, width]. BF16 shift, scale
    and optional gate are [rows, width], and weight is [width]. All operands
    are on one NPU with unit last-dimension stride. Contiguous integer indices
    contain one valid table row per token. Supply gate and branch together.

    Residual multiplication and addition round separately to BF16. RMSNorm
    reduces in FP32 and rounds to BF16 before the BF16 scale and shift stages.
    The residual aliases hidden when the gated update is omitted.
    """
    return INDEXED_ADALN_OPERATION.get_prepared().function(
        hidden, indices, shift, scale, weight, eps, gate=gate, branch=branch
    )


def indexed_gated_residual(
    hidden: torch.Tensor, indices: torch.Tensor, gate: torch.Tensor, branch: torch.Tensor
) -> torch.Tensor:
    """Return hidden + BF16(gate[indices] * branch) in fresh BF16 storage.

    The layouts and valid index rows follow indexed_adaln's gated update.
    """
    return INDEXED_GATED_RESIDUAL_OPERATION.get_prepared().function(hidden, indices, gate, branch)


def prepare_rms_norm() -> PreparedKernel:
    """Return the RMSNorm binding retained for the worker and graph lifetime."""
    return RMS_NORM_OPERATION.get_prepared()


def fused_add_rms_norm(
    value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute the startup binding without selection or retry."""
    return FUSED_ADD_RMS_NORM_OPERATION.get_prepared().function(value, residual, weight, eps)


def fused_add_gemma_rms_norm(
    value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Gemma RMSNorm of the residual sum and the sum in fresh tensors.

    The kernel uses an effective weight of 1 + weight. Inputs share a dtype
    (FP16, BF16 or FP32). Weight describes the normalized trailing dimensions.
    """
    return FUSED_ADD_GEMMA_RMS_NORM_OPERATION.get_prepared().function(value, residual, weight, eps)


def layer_norm(value: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """Execute the startup binding without selection or retry."""
    return LAYER_NORM_OPERATION.get_prepared().function(value, weight, bias, eps)


def rms_norm(input: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize without mutation or aliasing using the startup binding."""
    return RMS_NORM_OPERATION.get_prepared().function(input, weight, eps)


def wan_rms_norm(input: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Preserve Wan's eager FP32 mean/rsqrt and final BF16 rounding.

    Input is nonempty contiguous BF16 NPU [1, tokens, width]. Weight is
    contiguous BF16 or FP32 [width] on the same device. The Wan 14B kernel
    keeps squared values on chip when it can reproduce the ATen reduction.
    """
    return WAN_RMS_NORM_OPERATION.get_prepared().function(input, weight, eps)


def gemma_rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize with the effective weight 1 + weight."""
    return GEMMA_RMS_NORM_OPERATION.get_prepared().function(value, weight, eps)


def has_rms_norm_cast() -> bool:
    from xllm_kernel.ops.normalization.ascendc import HAS_RMS_NORM_CAST

    return HAS_RMS_NORM_CAST


def rms_norm_cast(input: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized activations in input precision and FP32 for MoE routing."""
    return RMS_NORM_CAST_OPERATION.get_prepared().function(input, weight, eps)


def rms_norm_gated(value: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply last-dimension RMSNorm and multiply by SiLU of the matching gate."""
    return RMS_NORM_GATED_OPERATION.get_prepared().function(value, gate, weight, eps)


def rms_norm_dynamic_quant(input: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fresh INT8 values and FP32 scales with one scale per leading index.

    RMSNorm uses a 1D weight over the last dimension of the FP16 or BF16
    input. Quantization is symmetric and reduces over that same dimension.
    """
    return RMS_NORM_DYNAMIC_QUANT_OPERATION.get_prepared().function(input, weight, eps)


def fused_add_rms_norm_dynamic_quant(
    value: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return quantized activations, per-token scales and updated residual."""
    return FUSED_ADD_RMS_NORM_DYNAMIC_QUANT.get_prepared().function(value, residual, weight, eps)


def tp_add_rms_norm(
    partials: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce TP partials in FP32, add the residual and apply RMSNorm."""
    return TP_ADD_RMS_NORM.get_prepared().function(partials, residual, weight, eps)


def rms_norm_sigmoid_gated(value: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply RMSNorm, then multiply by the sigmoid of the gate."""
    return RMS_NORM_SIGMOID_GATED.get_prepared().function(value, gate, weight, eps)


def fused_eh_norm(
    embed: torch.Tensor, carried: torch.Tensor, enorm_weight: torch.Tensor, hnorm_weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Normalize embedding and carried states independently, then concatenate them."""
    return FUSED_EH_NORM.get_prepared().function(embed, carried, enorm_weight, hnorm_weight, eps)

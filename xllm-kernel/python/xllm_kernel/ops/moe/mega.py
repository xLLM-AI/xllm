# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Fused expert-parallel MoE supplied by the external CANN package.

This context-based ABI is distinct from the legacy moe.mega_moe binding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from xllm_kernel.catalog import BackendModule, Operation
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import OpContract

if TYPE_CHECKING:
    import torch
    from cann_ops_transformer.ops.mc2.mega_moe import SymmBuffer
    from torch.distributed import ProcessGroup


CANN_BINDINGS = (("transformer_mega_moe", "npu_mega_moe", ("topk_ids",)),)
CANN_OPERATIONS = tuple(
    Operation(
        OpContract(name, 1, mutates, False, name),
        (
            BackendModule(
                module="xllm_kernel.ops.moe.ops_transformer",
                platform=PlatformEnum.NPU,
                requires=("torch_npu", "cann_ops_transformer"),
                implementations=(f"npu.ops_transformer.{name}",),
            ),
        ),
    )
    for name, _, mutates in CANN_BINDINGS
)
_CANN_OPERATIONS = {operation.contract.operation: operation for operation in CANN_OPERATIONS}
OPERATIONS = CANN_OPERATIONS


def get_symm_buffer_for_mega_moe(
    group: ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    *,
    max_recv_token_num: int = 0,
    dispatch_quant_mode: int = 0,
    dispatch_quant_out_dtype: torch.dtype | None = None,
    combine_quant_mode: int = 0,
    comm_alg: str = "",
    combine_comm_mode: int = 0,
    topk_weights_type: int = 0,
) -> SymmBuffer:
    """Create the communication context and buffer for the transformer MegaMoE ABI.

    Pass the returned object's ``context``, ``ep_world_size`` and
    ``ccl_buffer_size`` to :func:`mega_moe`, and call its ``destroy`` method
    before destroying the process group.
    """
    import cann_ops_transformer

    return cann_ops_transformer.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        max_recv_token_num=max_recv_token_num,
        dispatch_quant_mode=dispatch_quant_mode,
        dispatch_quant_out_dtype=dispatch_quant_out_dtype,
        combine_quant_mode=combine_quant_mode,
        comm_alg=comm_alg,
        combine_comm_mode=combine_comm_mode,
        topk_weights_type=topk_weights_type,
    )


def mega_moe(
    context: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weight1: list[torch.Tensor],
    weight2: list[torch.Tensor],
    moe_expert_num: int,
    ep_world_size: int,
    ccl_buffer_size: int,
    weight_scales1: list[torch.Tensor] | None = None,
    weight_scales2: list[torch.Tensor] | None = None,
    bias1: list[torch.Tensor] | None = None,
    bias2: list[torch.Tensor] | None = None,
    x_active_mask: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    shared_weight1: list[torch.Tensor] | None = None,
    shared_weight2: list[torch.Tensor] | None = None,
    shared_weight_scales1: list[torch.Tensor] | None = None,
    shared_weight_scales2: list[torch.Tensor] | None = None,
    shared_bias1: list[torch.Tensor] | None = None,
    shared_bias2: list[torch.Tensor] | None = None,
    mask_buffer: torch.Tensor | None = None,
    max_recv_token_num: int = 0,
    dispatch_quant_mode: int = 0,
    combine_quant_mode: int = 0,
    comm_alg: str = "",
    combine_comm_mode: int = 0,
    num_max_tokens_per_rank: int = 0,
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    activation_params: dict[str, float] | None = None,
    dispatch_quant_out_dtype: int | None = None,
    shared_expert_quant_out_dtype: int | None = None,
    weight1_type: int | None = None,
    weight2_type: int | None = None,
    shared_weight1_type: int | None = None,
    shared_weight2_type: int | None = None,
    topo_type: int | None = None,
    rank_num_per_server: int | None = None,
    topk_weights_type: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch tokens, compute local experts and combine their weighted outputs."""
    return (
        _CANN_OPERATIONS["transformer_mega_moe"]
        .get_prepared()
        .function(
            context,
            x,
            topk_ids,
            topk_weights,
            weight1,
            weight2,
            moe_expert_num,
            ep_world_size,
            ccl_buffer_size,
            weight_scales1=weight_scales1,
            weight_scales2=weight_scales2,
            bias1=bias1,
            bias2=bias2,
            x_active_mask=x_active_mask,
            scales=scales,
            shared_weight1=shared_weight1,
            shared_weight2=shared_weight2,
            shared_weight_scales1=shared_weight_scales1,
            shared_weight_scales2=shared_weight_scales2,
            shared_bias1=shared_bias1,
            shared_bias2=shared_bias2,
            mask_buffer=mask_buffer,
            max_recv_token_num=max_recv_token_num,
            dispatch_quant_mode=dispatch_quant_mode,
            combine_quant_mode=combine_quant_mode,
            comm_alg=comm_alg,
            combine_comm_mode=combine_comm_mode,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            activation=activation,
            activation_clamp=activation_clamp,
            activation_params=activation_params,
            dispatch_quant_out_dtype=dispatch_quant_out_dtype,
            shared_expert_quant_out_dtype=shared_expert_quant_out_dtype,
            weight1_type=weight1_type,
            weight2_type=weight2_type,
            shared_weight1_type=shared_weight1_type,
            shared_weight2_type=shared_weight2_type,
            topo_type=topo_type,
            rank_num_per_server=rank_num_per_server,
            topk_weights_type=topk_weights_type,
        )
    )


transformer_mega_moe = mega_moe

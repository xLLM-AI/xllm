# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""MindIE-SD RainFusion for unpadded Wan video tokens after SP exchange."""

import torch
from mindiesd import sparse_attention

from xllm_kernel.ops.attention.rainfusion import WAN_RAINFUSION_OPERATION
from xllm_kernel.platform import PlatformEnum
from xllm_kernel.registry import register_kernel


@register_kernel(
    name=WAN_RAINFUSION_OPERATION.implementations[0],
    platform=PlatformEnum.NPU,
    execution_modes=("eager",),
    input_domain="Wan BF16 BSND video self-attention with head dimension 128.",
    priority=1,
    solution="mindiesd",
    binding="mindiesd.sparse_attention",
    contract=WAN_RAINFUSION_OPERATION.contract,
)
def wan_rainfusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    sparse_type: str,
    sparsity: float,
) -> torch.Tensor:
    # The SDK owns both spatial permutations, including unaligned frame edges.
    latent_shape = list(grid)
    return sparse_attention(
        query,
        key,
        value,
        sparse_type=sparse_type,
        input_layout="BSND",
        head_num=query.shape[2],
        block_size=128,
        latent_shape_q=latent_shape,
        latent_shape_k=latent_shape,
        sparsity=sparsity,
        precision="bf16",
    )

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""TorchNPU implementations of dense multi-head attention."""

from __future__ import annotations

from xllm_kernel.ops.attention.mha import FUSION_ATTENTION, PACKED_ATTENTION, AttentionLayout
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    @register_kernel(
        name=FUSION_ATTENTION.implementations[0],
        contract=FUSION_ATTENTION.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Unmasked BSND or BNSD tensors with an optional attention scale.",
        solution="torch",
        binding="torch_npu",
    )
    def fusion_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        scale: float | None = None,
        layout: AttentionLayout = "BSND",
    ) -> torch.Tensor:
        return torch.ops.npu.npu_fusion_attention(
            query,
            key,
            value,
            head_num=query.size(2 if layout == "BSND" else 1),
            input_layout=layout,
            scale=query.size(-1) ** -0.5 if scale is None else scale,
            pre_tockens=65535,
            next_tockens=65535,
            # ACL Graph requires the auxiliary mask stream to rejoin the capture stream.
            sync=torch.npu.is_current_stream_capturing(),
        )[0]

    @register_kernel(
        name=PACKED_ATTENTION.implementations[0],
        contract=PACKED_ATTENTION.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Packed TND tensors with matching Q and KV segment boundaries.",
        solution="torch",
        binding="torch_npu",
    )
    def packed_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_ends: list[int],
    ) -> torch.Tensor:
        return torch.ops.npu.npu_fused_infer_attention_score(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            actual_seq_lengths=sequence_ends,
            actual_seq_lengths_kv=sequence_ends,
            num_heads=query.size(1),
            num_key_value_heads=key.size(1),
            scale=query.size(-1) ** -0.5,
            input_layout="TND",
        )[0]

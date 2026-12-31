# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""TorchNPU implementations of dense multi-head attention."""

from __future__ import annotations

from xllm_kernel.ops.attention.mha import FUSION_ATTENTION, PACKED_ATTENTION
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    def _is_head_first(tensor: torch.Tensor) -> bool:
        # BSND views of head-first storage have a smaller token stride than head stride.
        strides = tensor.stride()
        return strides[1] < strides[2]

    @register_kernel(
        name=FUSION_ATTENTION.implementations[0],
        contract=FUSION_ATTENTION.contract,
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Unmasked attention on [batch, tokens, heads, head_dim] tensors.",
        solution="torch",
        binding="torch_npu",
    )
    def fusion_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        heads = query.size(2)
        head_first = _is_head_first(query) and _is_head_first(key) and _is_head_first(value)
        if head_first:
            query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        output = torch.ops.npu.npu_fusion_attention(
            query,
            key,
            value,
            head_num=heads,
            input_layout="BNSD" if head_first else "BSND",
            scale=query.size(-1) ** -0.5 if scale is None else scale,
            pre_tockens=65535,
            next_tockens=65535,
            # ACL Graph requires the auxiliary mask stream to rejoin the capture stream.
            sync=torch.npu.is_current_stream_capturing(),
        )[0]
        return output.transpose(1, 2) if head_first else output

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

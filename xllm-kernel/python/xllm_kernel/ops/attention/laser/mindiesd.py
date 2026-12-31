# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""MindIE-SD dense attention with an explicit Laser selection."""

from xllm_kernel.ops.attention import _load_mindiesd
from xllm_kernel.ops.attention.laser import OPERATION
from xllm_kernel.platform import PlatformEnum, current_platform
from xllm_kernel.registry import register_kernel

if current_platform.is_npu():
    import torch

    attention_forward = _load_mindiesd().attention_forward
    _INPUT_SCALE = 256.0

    @register_kernel(
        name=OPERATION.implementations[0],
        platform=PlatformEnum.NPU,
        execution_modes=("eager", "aclgraph"),
        input_domain="Dense FP16/BF16 BNSD attention with head dimension at most 128.",
        solution="mindiesd",
        binding="mindiesd.attention_forward",
        contract=OPERATION.contract,
    )
    def laser_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        # The SDK stores unscaled QK and V in FP16. H3's BF16 outliers overflow
        # that workspace; binary rescaling preserves the attention formula.
        # Keep xLLM's prepared choice independent of another application's SDK
        # environment. The SDK owns short-sequence and platform dispatch.
        output = attention_forward(
            query / _INPUT_SCALE,
            key / _INPUT_SCALE,
            value / _INPUT_SCALE,
            scale=scale * _INPUT_SCALE**2,
            head_first=True,
            opt_mode="manual",
            op_type="ascend_laser_attention",
            layout="BNSD",
            use_env_override=False,
        )
        return output * _INPUT_SCALE

    def packed_laser_attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """Fuse input packing for supported Wan self-attention shapes on MindIE-SD 3.3.4."""
        batch, heads, tokens, dim = query.shape
        if (
            batch != 1
            or heads not in (5, 10)
            or dim != 128
            or not 4096 <= tokens <= 219600
            or any(
                tensor.dtype != torch.bfloat16
                or tensor.shape != query.shape
                or not tensor.transpose(1, 2).is_contiguous()
                for tensor in (query, key, value)
            )
        ):
            return laser_attention(query, key, value, scale)

        # Only the packed path requires Triton and the version-specific SDK internals.
        from mindiesd.layers import _custom_ops
        from mindiesd.layers.flash_attn.ascend_laser_attention import MAX_TOKEN, AscendLaserAttention

        from xllm_kernel.ops.attention.laser.triton._pack import _pack

        # attention_forward infers KV length from shape. Pass the real suffix
        # length to the SDK op so padded keys are excluded from the softmax.
        padding = -tokens % 256
        padded = tokens + padding
        _, output = _custom_ops.laser_attention(
            _pack(query, padded, input_scale=_INPUT_SCALE),
            _pack(key, padded, input_scale=_INPUT_SCALE),
            _pack(value, padded, input_scale=_INPUT_SCALE, is_value=True),
            scale_value=scale * _INPUT_SCALE**2,
            head_num=heads,
            pre_tokens=padding or MAX_TOKEN,
        )
        return AscendLaserAttention.la_postprocess_output(output, query.dtype, tokens, dim) * _INPUT_SCALE

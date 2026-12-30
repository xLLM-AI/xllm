# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""GDN model entry points accepting tensor metadata on NPU."""

from xllm_kernel.ops.attention.gdn import (
    causal_conv1d_prefill_with_tensor_metadata as causal_conv1d_prefill,
)
from xllm_kernel.ops.attention.gdn import (
    causal_conv1d_qkv_prefill_with_tensor_metadata as causal_conv1d_qkv_prefill,
)

__all__ = ["causal_conv1d_prefill", "causal_conv1d_qkv_prefill"]

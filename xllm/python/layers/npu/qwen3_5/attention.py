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

"""NPU-specific Qwen3.5 full-attention fusion."""

from __future__ import annotations

import torch
import xllm_kernel
from xllm_kernel.ops.positional_encoding import prepare_split_qkv_rmsnorm_mrope

from xllm.python.layers.flash_comm1 import get_flash_comm1_context
from xllm.python.layers.npu.flash_comm1 import FlashComm1RowParallelLinear
from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm
from xllm.python.layers.qwen3_5.attention import Qwen3_5Attention
from xllm.python.layers.qwen3_5.common import (
    PartialRotaryEmbedding,
    Qwen3_5AttentionConfig,
    RotaryInput,
)


class NpuQwen3_5Attention(Qwen3_5Attention):
    """Qwen3.5 attention with optional fused QKV splitting, RMSNorm and M-RoPE."""

    normalization_cls = NpuGemmaRMSNorm
    row_parallel_cls = FlashComm1RowParallelLinear

    def __init__(
        self,
        cfg: Qwen3_5AttentionConfig,
        layer_id: int,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
    ) -> None:
        super().__init__(cfg, layer_id, device, rotary)
        if (
            rotary.mrope_gather_pattern is None
            and device.type in ("npu", "privateuseone")
            and cfg.dtype == torch.bfloat16
            and cfg.attn_output_gate
            and bool(rotary.mrope_section)
            and rotary.head_dim == 64
            and self.head_dim == 256
            and prepare_split_qkv_rmsnorm_mrope(self.num_heads, self.num_kv_heads)
        ):
            rotary.mrope_gather_pattern = xllm_kernel.build_split_qkv_rmsnorm_mrope_gather_pattern(
                rotary.mrope_section, rotary.mrope_interleaved, device
            )

    def _finish_loading(self) -> None:
        if self.rotary.mrope_gather_pattern is None:
            return

        with torch.no_grad():
            for parameter in (self.qkv_proj.weight, self.qkv_proj.bias):
                if parameter is not None:
                    qg_rows = parameter[: 2 * self.q_size]
                    qg_rows.copy_(qg_rows.view(self.num_heads, 2, -1).transpose(0, 1).reshape_as(qg_rows))
            self.q_norm.weight.add_(1.0)
            self.k_norm.weight.add_(1.0)

    def _project_qkv(
        self,
        hidden: torch.Tensor,
        rotary: RotaryInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        flash_comm1 = get_flash_comm1_context()
        if flash_comm1 is not None:
            hidden = flash_comm1.gather(hidden)
        if isinstance(rotary, tuple):
            return super()._project_qkv(hidden, rotary)
        query, key, value, gate = xllm_kernel.split_qkv_rmsnorm_mrope(
            self.qkv_proj(hidden),
            self.q_norm.weight,
            self.k_norm.weight,
            rotary,
            self.rotary.mrope_gather_pattern,
            self.cfg.rms_norm_eps,
            self.num_kv_heads,
        )
        return query.flatten(1), key.flatten(1), value.flatten(1), gate.flatten(1)

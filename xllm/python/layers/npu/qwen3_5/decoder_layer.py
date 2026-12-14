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

"""NPU-owned Qwen3.5 decoder layer."""

from __future__ import annotations

import torch
import torch.nn as nn

from xllm.python.layers.moe_parallel import Eplv2CommPolicy, TokenParallelLayout
from xllm.python.layers.npu.flash_comm1 import FlashComm1GatedMLP
from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm
from xllm.python.layers.npu.qwen3_5.attention import NpuQwen3_5Attention
from xllm.python.layers.npu.qwen3_5.gated_delta_net import NpuQwen3_5GatedDeltaNet
from xllm.python.layers.npu.qwen3_5.moe import NpuQwen3_5SparseMoEBlock
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding, Qwen3_5DecoderConfig
from xllm.python.layers.qwen3_5.decoder_layer import Qwen3_5DecoderLayer
from xllm.python.model_executor.forward_context import wait_for_kv_layer


class NpuQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    attention_cls = NpuQwen3_5Attention
    gated_delta_net_cls = NpuQwen3_5GatedDeltaNet
    sparse_moe_cls = NpuQwen3_5SparseMoEBlock
    normalization_cls = NpuGemmaRMSNorm
    dense_mlp_cls = FlashComm1GatedMLP

    def __init__(
        self,
        cfg: Qwen3_5DecoderConfig,
        layer_id: int,
        device: torch.device,
        rotary: PartialRotaryEmbedding,
        *,
        comm_policy: Eplv2CommPolicy | None = None,
    ) -> None:
        self._comm_policy = comm_policy
        super().__init__(cfg, layer_id, device, rotary)

    def _build_sparse_moe(
        self,
        cfg: Qwen3_5DecoderConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> nn.Module:
        return NpuQwen3_5SparseMoEBlock(cfg, dtype, device, comm_policy=self._comm_policy)

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        mrope_cos_sin: torch.Tensor | None = None,
        *,
        output_layout: TokenParallelLayout | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if output_layout is None:
            return super().forward(hidden, residual, positions, mrope_cos_sin)
        if not isinstance(self.mlp, NpuQwen3_5SparseMoEBlock):
            raise ValueError("Qwen3.5 SP decoder output requires an EPLv2 MoE layer")
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        wait_for_kv_layer(self.layer_id)
        attn_input = output_layout.gather(hidden)
        if self.layer_type == "full_attention":
            hidden = self.self_attn(positions, attn_input, mrope_cos_sin, output_layout=output_layout)
        else:
            hidden = self.linear_attn(attn_input, output_layout=output_layout)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden, token_layout=output_layout, token_mask=token_mask), residual

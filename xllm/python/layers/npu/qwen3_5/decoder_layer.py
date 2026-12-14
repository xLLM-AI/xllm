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

from typing import cast

from xllm.python.layers.npu.flash_comm1 import FlashComm1GatedMLP
from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm
from xllm.python.layers.npu.qwen3_5.attention import NpuQwen3_5Attention
from xllm.python.layers.npu.qwen3_5.gated_delta_net import NpuQwen3_5GatedDeltaNet
from xllm.python.layers.npu.qwen3_5.moe import NpuQwen3_5SparseMoEBlock
from xllm.python.layers.qwen3_5.decoder_layer import Qwen3_5DecoderLayer


class NpuQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    attention_cls = NpuQwen3_5Attention
    gated_delta_net_cls = NpuQwen3_5GatedDeltaNet
    sparse_moe_cls = NpuQwen3_5SparseMoEBlock
    normalization_cls = NpuGemmaRMSNorm
    dense_mlp_cls = FlashComm1GatedMLP

    def prepare_weights_nz(self, *, pack_row_parallel: bool) -> None:
        if self.layer_type == "full_attention":
            cast(NpuQwen3_5Attention, self.self_attn).prepare_weights_nz(pack_output=pack_row_parallel)
        if isinstance(self.mlp, NpuQwen3_5SparseMoEBlock):
            self.mlp.prepare_weights_nz()
        else:
            cast(FlashComm1GatedMLP, self.mlp).prepare_weights_nz(pack_down=pack_row_parallel)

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

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional as F
from xllm_kernel.ops.positional_encoding import partial_rotary_embedding

from xllm.python import kernels
from xllm.python.kernels_npu.qwen4_qsa import Qsa
from xllm.python.layers.npu.layernorm import NpuGemmaRMSNorm
from xllm.python.layers.npu.qwen3_5.attention import NpuQwen3_5Attention
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding, RotaryInput
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader

if TYPE_CHECKING:
    from xllm.python.models.qwen4 import Qwen4Config


class Qwen4Attention(NpuQwen3_5Attention):
    def __init__(self, cfg: Qwen4Config, layer_id: int, device: torch.device, rotary: PartialRotaryEmbedding) -> None:
        super().__init__(cfg, layer_id, device, rotary)
        dim = cfg.indexer_head_dim
        self.index_qk = nn.Linear(
            cfg.hidden_size, (cfg.indexer_n_heads + 1) * dim, bias=False, dtype=cfg.dtype, device=device
        )
        self.index_q_norm = NpuGemmaRMSNorm(dim, cfg.rms_norm_eps, cfg.dtype, device)
        self.index_k_norm = NpuGemmaRMSNorm(dim, cfg.rms_norm_eps, cfg.dtype, device)
        self.qsa = Qsa(cfg)

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        super().load_weights(weights, context)
        weights.load_tensor(self.index_qk.weight, "indexer.index_qk_proj.weight")
        weights.load_tensor(self.index_q_norm.weight, "indexer.q_layernorm.weight")
        weights.load_tensor(self.index_k_norm.weight, "indexer.k_layernorm.weight")

    def forward(self, hidden: torch.Tensor, rotary: RotaryInput) -> torch.Tensor:
        batch = self.qsa.prepare(self.rotary)
        sparse = batch.sparse
        dim = self.index_k_norm.weight.numel()
        projected = self.index_qk(hidden) if sparse is not None else F.linear(hidden, self.index_qk.weight[-dim:])
        key = projected[:, -dim:] if sparse is not None else projected
        self.qsa.update_index(batch, key, self.index_k_norm)

        q, k, v, gate = self._project_qkv(hidden, rotary)
        if sparse is not None:
            index_q = projected[:, :-dim].reshape(hidden.size(0), -1, dim)
            index_q = partial_rotary_embedding(self.index_q_norm(index_q.contiguous()), *batch.query_rope)
            output = self.qsa.attend(sparse, q, k, v, index_q)
        else:
            output = self.attn(q, k, v)
        output = kernels.fused_sigmoid_mul(output, cast("torch.Tensor", gate))
        return cast("torch.Tensor", self.o_proj(output))

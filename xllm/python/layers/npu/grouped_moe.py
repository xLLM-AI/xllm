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

import torch
import torch.nn as nn
import xllm_kernel

from xllm.python.layers.moe_parallel import (
    RoutedMoEConfig,
    dp_gather_tokens,
    reduce_and_scatter,
)


class NpuGroupedMoE(nn.Module):
    reduce_results = True

    def __init__(self, cfg: RoutedMoEConfig, device: torch.device) -> None:
        super().__init__()
        local_experts = cfg.num_experts // cfg.ep_size
        local_intermediate = cfg.moe_intermediate_size // cfg.moe_tp_size
        self.top_k = cfg.num_experts_per_tok
        self.renormalize = cfg.norm_topk_prob
        self.num_experts = cfg.num_experts
        self.start_expert = cfg.ep_rank * local_experts
        self.moe_tp_size = cfg.moe_tp_size
        self.ep_size = cfg.ep_size
        self.dp_size = cfg.dp_size
        self.dp_rank = cfg.dp_rank

        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, dtype=cfg.dtype, device=device)
        self.w13 = nn.Parameter(
            torch.empty(local_experts, cfg.hidden_size, 2 * local_intermediate, dtype=cfg.dtype, device=device)
        )
        self.w2 = nn.Parameter(
            torch.empty(local_experts, local_intermediate, cfg.hidden_size, dtype=cfg.dtype, device=device)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gathered_states, scatter_state = dp_gather_tokens(hidden_states, self.dp_size, self.dp_rank)
        topk_weights, topk_ids = xllm_kernel.moe_fused_topk(
            self.gate(gathered_states), self.top_k, self.renormalize, "softmax"
        )
        output = xllm_kernel.grouped_moe_bf16(
            gathered_states,
            topk_weights,
            topk_ids,
            self.w13,
            self.w2,
            self.num_experts,
            self.start_expert,
        )
        return reduce_and_scatter(
            output,
            scatter_state,
            reduce_results=self.reduce_results,
            moe_tp_size=self.moe_tp_size,
            ep_size=self.ep_size,
        )

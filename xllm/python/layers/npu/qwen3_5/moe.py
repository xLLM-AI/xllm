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

"""NPU-owned Qwen3.5 sparse MoE composition."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import xllm_kernel

from xllm.python import distributed
from xllm.python.layers.npu.grouped_moe import NpuGroupedMoE
from xllm.python.layers.npu.mega_moe_metadata import MegaMoeMetadata
from xllm.python.layers.qwen3_5.common import Qwen3_5MoEConfig
from xllm.python.layers.qwen3_5.moe import Qwen3_5SparseMoEBlockBase
from xllm.python.model_executor.forward_context import get_execution_context


def _pad_token_rows(tensor: torch.Tensor, token_capacity: int) -> torch.Tensor:
    token_count = tensor.shape[0]
    if token_count == token_capacity:
        return tensor.contiguous()
    return F.pad(tensor, (0, 0, 0, token_capacity - token_count))


class _MegaMoE(NpuGroupedMoE):
    _mega_moe_context: torch.Tensor

    def __init__(self, cfg: Qwen3_5MoEConfig, device: torch.device) -> None:
        super().__init__(cfg, device)
        self.tp_rank = cfg.tp_rank
        self._mega_moe_ccl_buffer_size = cfg.mega_moe_ccl_buffer_size
        self._mega_moe_num_max_tokens_per_rank = cfg.mega_moe_num_max_tokens_per_rank
        self.register_buffer("_mega_moe_context", cfg.mega_moe_context, persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        metadata = get_execution_context(MegaMoeMetadata)
        if metadata is None:
            raise RuntimeError("MegaMoe execution metadata is unavailable")
        active_token_mask = metadata.active_token_mask
        if active_token_mask is None:
            return super().forward(hidden_states)
        token_capacity = active_token_mask.shape[0]
        if hidden_states.size(0) > token_capacity:
            raise RuntimeError(
                f"MegaMoe input has {hidden_states.size(0)} rows, exceeding token capacity {token_capacity}"
            )
        if self.tp_rank == 0:
            topk_weights, topk_ids = xllm_kernel.moe_fused_topk(
                self.gate(hidden_states), self.top_k, self.renormalize, "softmax"
            )
            owner_input = _pad_token_rows(hidden_states, token_capacity)
            topk_weights = _pad_token_rows(topk_weights.to(torch.float32), token_capacity)
            topk_ids = _pad_token_rows(topk_ids.to(torch.int32), token_capacity)
        else:
            owner_input = metadata.dummy_input
            topk_weights = metadata.dummy_topk_weights
            topk_ids = metadata.dummy_topk_ids
            if owner_input is None or topk_weights is None or topk_ids is None:
                raise RuntimeError("MegaMoe non-owner dummy inputs are unavailable")

        owner_output = xllm_kernel.mega_moe(
            self._mega_moe_context,
            owner_input,
            topk_ids,
            topk_weights,
            self.w13,
            self.w2,
            None,
            None,
            self.num_experts,
            self.ep_size,
            self._mega_moe_ccl_buffer_size,
            self._mega_moe_num_max_tokens_per_rank,
            active_token_mask,
        )

        if self.tp_rank == 0:
            output = owner_output[: hidden_states.shape[0]].contiguous()
        else:
            output = torch.empty_like(hidden_states)
        distributed.broadcast_(output, 0, "tp")
        return output


class NpuQwen3_5SparseMoEBlock(Qwen3_5SparseMoEBlockBase):
    """NPU Qwen3.5 routed and shared experts with topology-safe reductions."""

    def __init__(
        self,
        cfg: Qwen3_5MoEConfig,
        device: torch.device,
    ) -> None:
        if cfg.dtype != torch.bfloat16:
            raise NotImplementedError("NPU Qwen3.5 routed experts currently support BF16 only")
        super().__init__(cfg, device)
        self.experts = (_MegaMoE if cfg.enable_mega_moe else NpuGroupedMoE)(cfg, device)
        self.experts.reduce_results = not self.fuse_reductions

    def _pack_gate_up(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((gate.transpose(1, 2), up.transpose(1, 2)), dim=2)

    def _pack_down(self, down: torch.Tensor) -> torch.Tensor:
        return down.transpose(1, 2).contiguous()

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
import torch.nn as nn
import torch.nn.functional as F

from xllm.python import distributed, kernels
from xllm.python.kernels_npu.weight_layout import prepare_bf16_weight_nz
from xllm.python.layers.moe_parallel import dp_gather_tokens, reduce_and_scatter, shared_expert_stream
from xllm.python.layers.npu.gated_mlp import NpuGatedMLP
from xllm.python.layers.npu.mega_moe_metadata import MegaMoeMetadata
from xllm.python.layers.qwen3_5.common import Qwen3_5MoEConfig
from xllm.python.layers.qwen3_5.moe import Qwen3_5SparseMoEBlockBase
from xllm.python.model_executor.forward_context import get_execution_context
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader


def _pad_token_rows(tensor: torch.Tensor, token_capacity: int) -> torch.Tensor:
    token_count = tensor.shape[0]
    if token_count > token_capacity:
        raise RuntimeError(f"MegaMoe input has {token_count} rows, exceeding token capacity {token_capacity}")
    if token_count == token_capacity:
        return tensor.contiguous()
    return F.pad(tensor, (0, 0, 0, token_capacity - token_count))


class _SharedExpertExecution:
    """Launch shared Cube and Vector work at the routed branch's milestones."""

    def __init__(self, block: NpuQwen3_5SparseMoEBlock, hidden: torch.Tensor, stream: torch.npu.Stream) -> None:
        self.block = block
        self.hidden = hidden
        self.stream = stream
        self.gate: torch.Tensor
        self.gate_up_result: torch.Tensor
        self.activated: torch.Tensor
        self.output: torch.Tensor

    def gate_up(self) -> None:
        self.stream.wait_stream(torch.npu.current_stream(self.hidden.device))
        self.hidden.record_stream(self.stream)
        with torch.npu.stream(self.stream):
            self.gate = self.block.shared_expert_gate(self.hidden)
            self.gate_up_result = self.block.shared_expert.forward_gate_up(self.hidden)

    def activate(self, *, wait_for_routed: bool = True) -> None:
        # Run shared Vector work alongside routed GMM2.
        if wait_for_routed:
            self.stream.wait_stream(torch.npu.current_stream(self.hidden.device))
        with torch.npu.stream(self.stream):
            self.activated = self.block.shared_expert.forward_activation(self.gate_up_result)
            self.gate = self.gate.sigmoid()

    def down(self, *, wait_for_routed: bool = True) -> None:
        # Run shared Down alongside routed token combine.
        if wait_for_routed:
            self.stream.wait_stream(torch.npu.current_stream(self.hidden.device))
        with torch.npu.stream(self.stream):
            self.output = self.block.shared_expert.forward_down(self.activated)

    def finish(self) -> torch.Tensor:
        current = torch.npu.current_stream(self.hidden.device)
        current.wait_stream(self.stream)
        self.output.record_stream(current)
        self.gate.record_stream(current)
        return self.block.shared_expert.down_proj.forward_reduce(self.output) * self.gate


class _NpuQwen3_5Experts(nn.Module):
    """BF16 routed experts in NPU grouped-matmul layout."""

    _mega_moe_context: torch.Tensor | None

    def __init__(
        self,
        cfg: Qwen3_5MoEConfig,
        dtype: torch.dtype,
        device: torch.device,
        reduce_results: bool,
    ) -> None:
        super().__init__()
        if dtype != torch.bfloat16:
            raise NotImplementedError("NPU Qwen3.5 routed experts currently support BF16 only")
        local_experts = cfg.num_experts // cfg.ep_size
        local_intermediate = cfg.moe_intermediate_size // cfg.moe_tp_size
        self.top_k = cfg.num_experts_per_tok
        self.renormalize = cfg.norm_topk_prob
        self.num_experts = cfg.num_experts
        self.local_experts = local_experts
        self.start_expert = cfg.ep_rank * local_experts
        self.moe_tp_size = cfg.moe_tp_size
        self.ep_size = cfg.ep_size
        self.dp_size = cfg.dp_size
        self.dp_rank = cfg.dp_rank
        self.tp_rank = cfg.tp_rank
        self.reduce_results = reduce_results
        self._mega_moe_ccl_buffer_size = cfg.mega_moe_ccl_buffer_size
        self._mega_moe_num_max_tokens_per_rank = cfg.mega_moe_num_max_tokens_per_rank
        self._enable_mega_moe = cfg.enable_mega_moe
        self.register_buffer(
            "_mega_moe_context",
            cfg.mega_moe_context,
            persistent=False,
        )
        if self._enable_mega_moe and cfg.mega_moe_context is None:
            raise ValueError("MegaMoe token ownership requires a communication context")

        self.gate = nn.Linear(
            cfg.hidden_size,
            cfg.num_experts,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.w13 = nn.Parameter(
            torch.empty(
                local_experts,
                cfg.hidden_size,
                2 * local_intermediate,
                dtype=dtype,
                device=device,
            )
        )
        self.w2 = nn.Parameter(
            torch.empty(
                local_experts,
                local_intermediate,
                cfg.hidden_size,
                dtype=dtype,
                device=device,
            )
        )

    def _route(
        self,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if router_logits.device.type in ("npu", "privateuseone"):
            from xllm.python.kernels_npu.moe import moe_fused_topk_v2

            return moe_fused_topk_v2(router_logits, self.top_k, self.renormalize)
        return kernels.moe_fused_topk(
            router_logits,
            self.top_k,
            self.renormalize,
            "softmax",
        )

    def _forward_ep_level1(
        self, hidden_states: torch.Tensor, shared: _SharedExpertExecution | None = None
    ) -> torch.Tensor:
        gathered_states, scatter_state = dp_gather_tokens(hidden_states, self.dp_size, self.dp_rank)
        logits = self.gate(gathered_states)
        if shared is not None:
            shared.gate_up()
        topk_weights, topk_ids = self._route(logits)
        expert_args = (
            gathered_states,
            topk_weights,
            topk_ids,
            self.w13,
            self.w2,
            self.num_experts,
            self.start_expert,
            self.local_experts,
        )
        if hidden_states.device.type in ("npu", "privateuseone"):
            from xllm.python.kernels_npu.moe import grouped_moe_bf16_staged

            output = grouped_moe_bf16_staged(
                *expert_args,
                fuse_ep_combine=True,
                before_gmm2=shared.activate if shared is not None else None,
                before_combine=shared.down if shared is not None else None,
            )
        else:
            output = kernels.grouped_moe_bf16(*expert_args)
        return reduce_and_scatter(
            output,
            scatter_state,
            reduce_results=self.reduce_results,
            moe_tp_size=self.moe_tp_size,
            ep_size=self.ep_size,
        )

    def forward(self, hidden_states: torch.Tensor, shared: _SharedExpertExecution | None = None) -> torch.Tensor:
        if not self._enable_mega_moe:
            return self._forward_ep_level1(hidden_states, shared)
        metadata = get_execution_context(MegaMoeMetadata)
        if metadata is None:
            raise RuntimeError("MegaMoe execution metadata is unavailable")
        active_token_mask = metadata.active_token_mask
        if active_token_mask is None:
            return self._forward_ep_level1(hidden_states, shared)
        if shared is not None:
            # MegaMoe owns the routed phase as one opaque operation.
            shared.gate_up()
            shared.activate(wait_for_routed=False)
            shared.down(wait_for_routed=False)
        token_capacity = active_token_mask.shape[0]
        if self.tp_rank == 0:
            topk_weights, topk_ids = self._route(self.gate(hidden_states))
            owner_input = _pad_token_rows(hidden_states, token_capacity)
            topk_weights = _pad_token_rows(topk_weights.to(torch.float32), token_capacity)
            topk_ids = _pad_token_rows(topk_ids.to(torch.int32), token_capacity)
        else:
            owner_input = metadata.dummy_input
            topk_weights = metadata.dummy_topk_weights
            topk_ids = metadata.dummy_topk_ids
            if owner_input is None or topk_weights is None or topk_ids is None:
                raise RuntimeError("MegaMoe non-owner dummy inputs are unavailable")

        context = self._mega_moe_context
        if context is None:
            raise RuntimeError("MegaMoe communication context is unavailable")
        owner_output = kernels.mega_moe(
            context,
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

    shared_expert: NpuGatedMLP
    shared_expert_cls = NpuGatedMLP

    def __init__(
        self,
        cfg: Qwen3_5MoEConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__(cfg, dtype, device)
        self._shared_stream: torch.npu.Stream | None = None
        self.experts = _NpuQwen3_5Experts(
            cfg,
            dtype,
            device,
            reduce_results=not self.fuse_reductions,
        )

    def load_weights(self, state: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        super().load_weights(state, context)
        if self.experts.w13.device.type in ("npu", "privateuseone"):
            self._shared_stream = shared_expert_stream(self.experts.w13.device)

    def prepare_weights_nz(self) -> None:
        self.shared_expert.prepare_weights_nz()
        self.experts.gate.weight.data = prepare_bf16_weight_nz(self.experts.gate.weight.data)
        self.experts.w13.data = prepare_bf16_weight_nz(self.experts.w13.data)
        self.experts.w2.data = prepare_bf16_weight_nz(self.experts.w2.data)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._shared_stream is None or hidden.shape[0] == 0:
            return super().forward(hidden)
        shared = _SharedExpertExecution(self, hidden, self._shared_stream)
        routed = self.experts(hidden, shared)
        output = routed + shared.finish()
        if self.fuse_reductions:
            distributed.tp_all_reduce(output)
        return output

    def _pack_gate_up(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((gate, up), dim=1).transpose(1, 2).contiguous()

    def _pack_down(self, down: torch.Tensor) -> torch.Tensor:
        return down.transpose(1, 2).contiguous()

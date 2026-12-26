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

"""MiniMax-M3 feed-forward layers and W8A8 expert parallelism."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from xllm.python.layers.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.moe_parallel import (
    Eplv2CommPolicy,
    TokenParallelLayout,
    eager_moe_ep_group_name,
    shared_expert_stream,
)
from xllm.python.model_executor.forward_context import get_execution_context, get_forward_context, in_acl_graph
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata, ExecutionMetadataSource, LayerCache
    from xllm.python.model_executor.input_batch import InputBatch
    from xllm.python.models.minimax_m3 import MiniMaxM3Config


def read_symmetric_w8a8_projection(weights: ScopedWeightLoader, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Read ModelSlim dynamic INT8 weights and a flat scale per output channel."""
    if weights.has(f"{name}.deq_scale"):
        raise ValueError(f"{name} does not support static W8A8")
    weight = weights.get_tensor(f"{name}.weight")
    if weight.ndim != 2 or weight.dtype != torch.int8:
        raise TypeError(f"{name} W8A8_DYNAMIC checkpoint weight must be a 2D int8 tensor")
    channels = weight.shape[0]
    scale = weights.get_tensor(f"{name}.weight_scale")
    offset = weights.get_tensor(f"{name}.weight_offset")
    for suffix, tensor in (("weight_scale", scale), ("weight_offset", offset)):
        if not tensor.is_floating_point():
            raise TypeError(f"{name}.{suffix} must be floating-point")
        if tensor.shape not in ((channels,), (channels, 1)):
            raise ValueError(f"{name}.{suffix} must have shape [{channels}] or [{channels}, 1]")
    if offset.any():
        raise ValueError(f"{name} W8A8_DYNAMIC checkpoint requires zero weight_offset")
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError(f"{name}.weight_scale must contain finite positive values")
    return weight, scale.flatten()


@dataclass(frozen=True, slots=True)
class MiniMaxM3MoEBatch:
    """One EP decision and local token mask shared by all MoE layers in a forward."""

    layout: TokenParallelLayout
    active_mask: torch.Tensor
    mc2_group: str | None
    is_dummy: bool


@dataclass(slots=True)
class _MiniMaxM3TokenMask:
    active: torch.Tensor


class MiniMaxM3Dispatch:
    metadata_type = _MiniMaxM3TokenMask

    def __init__(self, cfg: MiniMaxM3Config, parallel: ParallelLoadContext, device: torch.device) -> None:
        from xllm_kernel.ops.moe import has_moe_distribute

        self._parallel = parallel
        self._mc2_group: str | None = None
        supports_mc2 = device.type in ("npu", "privateuseone") and has_moe_distribute()
        self._policy = Eplv2CommPolicy.from_geometry(
            cfg.hidden_size,
            cfg.num_experts,
            parallel.ep_size,
            cfg.num_experts_per_tok,
            int(os.getenv("HCCL_BUFFSIZE", "200")),
            mode="auto" if supports_mc2 else "alltoall",
        )

    @property
    def graph_capture_token_limit(self) -> int:
        return 0 if self._policy.mode == "alltoall" else self._policy.mc2_capacity * self._parallel.tp_size

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        del layer_caches

    def build(self, input_batch: InputBatch, metadata: AttentionMetadata) -> _MiniMaxM3TokenMask:
        parallel = self._parallel
        if parallel.dp_size > 1:
            counts = metadata.raw_dp_execution_token_counts
            if len(counts) != parallel.dp_size:
                raise ValueError("MiniMax-M3 requires raw execution counts for every DP rank")
            valid = counts[parallel.dp_rank]
            if not 0 <= valid <= input_batch.num_tokens:
                raise ValueError("MiniMax-M3 active token count exceeds the local batch")
        else:
            valid = input_batch.query_start_loc[-1]
        active = torch.empty(input_batch.num_tokens, dtype=torch.bool, device=input_batch.input_ids.device)
        active[valid:].zero_()
        active[:valid].fill_(True)
        return _MiniMaxM3TokenMask(active)

    def allocate_persistent(self, input_batch: InputBatch, metadata: ExecutionMetadataSource) -> _MiniMaxM3TokenMask:
        capacity = input_batch.num_tokens_after_padding
        return _MiniMaxM3TokenMask(torch.zeros(capacity, dtype=torch.bool, device=input_batch.input_ids.device))

    def update_persistent(
        self, persistent_metadata: object, input_batch: InputBatch, metadata: ExecutionMetadataSource
    ) -> None:
        # Graph DP counts describe the bucket. Only the runner's padding mask
        # tracks the live requests when an empty rank becomes active on replay.
        if not isinstance(persistent_metadata, _MiniMaxM3TokenMask) or input_batch.is_padding is None:
            raise ValueError("MiniMax-M3 graph dispatch requires a persistent mask and padding information")
        if input_batch.is_padding.shape != persistent_metadata.active.shape:
            raise ValueError("MiniMax-M3 graph padding mask must match the capture bucket")
        torch.logical_not(input_batch.is_padding, out=persistent_metadata.active)

    def prepare(self, hidden: torch.Tensor) -> MiniMaxM3MoEBatch:
        from xllm.python import distributed

        parallel = self._parallel
        metadata = get_forward_context().metadata
        execution = get_execution_context(_MiniMaxM3TokenMask)
        if execution is None:
            raise RuntimeError("MiniMax-M3 requires EPLv2 execution metadata")
        layout = TokenParallelLayout.from_dp(
            hidden.shape[0],
            parallel.tp_size,
            parallel.tp_rank,
            parallel.dp_size,
            parallel.dp_rank,
            metadata.dp_execution_token_counts,
        )
        mask = layout.shard(execution.active)
        group = None
        if self._policy.select(layout.dispatch_tokens) == "mc2":
            if self._mc2_group is None:
                name, rank, size = distributed.moe_ep_hccl_info(hidden.device)
                if (rank, size) != (parallel.ep_rank, parallel.ep_size):
                    raise ValueError("MiniMax-M3 HCCL group does not match the configured EP rank and size")
                self._mc2_group = name
            group = self._mc2_group
            mask = layout.pad_dispatch(mask)
        # Speculative prefill gives idle DP ranks a full dummy query without
        # KV pages. Graph replay can reuse an idle bucket for live requests.
        is_dummy = not in_acl_graph() and (
            len(metadata.q_cu_seq_lens_host_values) == 1
            or (parallel.dp_size > 1 and metadata.raw_dp_execution_token_counts[parallel.dp_rank] == 0)
        )
        return MiniMaxM3MoEBatch(layout, mask, group, is_dummy=is_dummy)


class MiniMaxM3MLP(nn.Module):
    """Dense or shared MLP with checkpoint-selected BF16/W8A8 projections."""

    gate_up_proj: nn.Module | None
    gate_proj: nn.Module
    up_proj: nn.Module
    down_proj: nn.Module

    def __init__(self, cfg: MiniMaxM3Config, tp_size: int, device: torch.device, intermediate_size: int) -> None:
        super().__init__()
        if intermediate_size <= 0 or intermediate_size % tp_size:
            raise ValueError("MiniMax-M3 MLP width must be positive and divisible by attention TP")
        self._hidden_size = cfg.hidden_size
        self._local_intermediate = intermediate_size // tp_size
        self._tp_size = tp_size
        self._dtype = cfg.dtype
        self._device = device
        self._alpha = cfg.swiglu_alpha
        self._beta = cfg.swiglu_beta
        self._limit = cfg.swiglu_limit

    def _load_projection(
        self,
        weights: ScopedWeightLoader,
        name: str,
        in_features: int,
        out_features: int,
        shard_dim: int,
        context: ParallelLoadContext,
    ) -> nn.Module:
        scale = None
        if weights.has(f"{name}.weight_scale"):
            from xllm.python.models.deepseek_v32 import W8A8DynamicLinear

            weight, scale = read_symmetric_w8a8_projection(weights, name)
            linear = W8A8DynamicLinear(in_features, out_features, self._device)
        else:
            if weights.has(f"{name}.deq_scale"):
                raise ValueError(f"MiniMax-M3 MLP projection {name} does not support static W8A8")
            weight = weights.get_tensor(f"{name}.weight")
            if not weight.is_floating_point():
                raise TypeError(f"{name} checkpoint weight must be floating-point or have W8A8_DYNAMIC scales")
            if shard_dim == 0:
                linear = ColumnParallelLinear(
                    in_features, out_features, self._tp_size, dtype=self._dtype, device=self._device
                )
            else:
                # Reduce once, after the shared and routed streams have joined.
                linear = RowParallelLinear(
                    in_features,
                    out_features,
                    self._tp_size,
                    dtype=self._dtype,
                    device=self._device,
                    reduce_results=False,
                    use_checkpoint_layout=True,
                )
        shard = weights.shard_value(weight, f"{name}.weight", shard_dim, context.tp_rank, context.tp_size)
        weights.copy(linear.weight, shard, f"{name}.weight")
        if scale is not None:
            if shard_dim == 0:
                scale = weights.shard_value(scale, f"{name}.weight_scale", 0, context.tp_rank, context.tp_size)
            weights.copy(linear.weight_scale, scale.unsqueeze(-1), f"{name}.weight_scale")
            linear.weight_offset.zero_()
            linear.process_weights_after_loading()
        return linear

    def _load_gate_up(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> nn.Module:
        from xllm.python.models.deepseek_v32 import W8A8DynamicLinear

        linear = W8A8DynamicLinear(self._hidden_size, 2 * self._local_intermediate, self._device)
        # ModelSlim scales can be vectors or columns. Validate both source
        # widths independently before fusing the TP-local gate and up halves.
        for name, target in zip(("gate_proj", "up_proj"), linear.weight_scale.chunk(2), strict=True):
            weight, scale = read_symmetric_w8a8_projection(weights, name)
            if weight.shape != (self._local_intermediate * context.tp_size, self._hidden_size):
                raise ValueError(f"MiniMax-M3 {name} has unexpected shape {tuple(weight.shape)}")
            key = f"{name}.weight_scale"
            shard = weights.shard_value(scale, key, 0, context.tp_rank, context.tp_size)
            weights.copy(target, shard.unsqueeze(-1), key)
        weights.load_fused(
            linear.weight,
            ("gate_proj.weight", "up_proj.weight"),
            "gate_up_proj.weight",
            context.tp_rank,
            context.tp_size,
        )
        linear.weight_offset.zero_()
        linear.process_weights_after_loading()
        return linear

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        if weights.has("gate_proj.weight_scale") and weights.has("up_proj.weight_scale"):
            self.gate_up_proj = self._load_gate_up(weights, context)
        else:
            self.gate_up_proj = None
            self.gate_proj = self._load_projection(
                weights, "gate_proj", self._hidden_size, self._local_intermediate, 0, context
            )
            self.up_proj = self._load_projection(
                weights, "up_proj", self._hidden_size, self._local_intermediate, 0, context
            )
        self.down_proj = self._load_projection(
            weights, "down_proj", self._local_intermediate, self._hidden_size, 1, context
        )

    def forward_partial(self, hidden: torch.Tensor, *, dense: bool = False) -> torch.Tensor:
        if self.gate_up_proj is not None:
            gate_up = self.gate_up_proj(hidden)
        else:
            gate_up = torch.cat((self.gate_proj(hidden), self.up_proj(hidden)), dim=-1)
        activated = torch.ops.npu.npu_clipped_swiglu(
            gate_up, dim=-1, alpha=self._alpha, limit=self._limit, bias=self._beta, interleaved=False
        )
        # On A3 TP4, packing several prefills changes the BF16 dense GEMM
        # reduction order. Keep a stable row tile only for that projection.
        rows = activated.shape[0]
        if dense and self._tp_size == 4 and rows > 4 and isinstance(self.down_proj, RowParallelLinear):
            tile = 128
            if rows % tile:
                activated = torch.nn.functional.pad(activated, (0, 0, 0, tile - rows % tile))
            if activated.shape[0] == tile:
                return self.down_proj(activated)[:rows]
            return torch.cat([self.down_proj(chunk) for chunk in activated.split(tile)])[:rows]
        return self.down_proj(activated)

    def forward(self, hidden: torch.Tensor, layout: TokenParallelLayout | None = None) -> torch.Tensor:
        if layout is not None:
            return layout.reduce_scatter(self.forward_partial(layout.gather(hidden), dense=True))
        output = self.forward_partial(hidden, dense=True)
        if self._tp_size > 1:
            from xllm.python import distributed

            distributed.tp_all_reduce(output)
        return output


class MiniMaxM3MoE(nn.Module):
    """W8A8 routed experts with MC2 and eager All-to-AllV dispatch."""

    def __init__(self, cfg: MiniMaxM3Config, parallel: ParallelLoadContext, device: torch.device) -> None:
        super().__init__()
        self._cfg = cfg
        self._parallel = parallel
        self._local_experts = cfg.num_experts // parallel.ep_size
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, device=device, dtype=torch.float32)
        self.register_buffer(
            "e_score_correction_bias", torch.empty(cfg.num_experts, dtype=torch.float32, device=device)
        )
        self.register_buffer("experts_w13", torch.empty(0, dtype=torch.int8, device=device))
        self.register_buffer("experts_w2", torch.empty(0, dtype=torch.int8, device=device))
        self.register_buffer(
            "experts_w13_scale",
            torch.empty(self._local_experts, 2 * cfg.moe_intermediate_size, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "experts_w2_scale", torch.empty(self._local_experts, cfg.hidden_size, dtype=cfg.dtype, device=device)
        )
        self.shared_experts = (
            MiniMaxM3MLP(cfg, parallel.tp_size, device, cfg.shared_intermediate_size) if cfg.n_shared_experts else None
        )
        self._shared_stream: torch.npu.Stream | None = None

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        from xllm.python import kernels

        cfg = self._cfg
        first_expert = context.ep_rank * self._local_experts
        weights.load_tensor(self.gate.weight, "gate.weight")
        weights.load_tensor(self.e_score_correction_bias, "e_score_correction_bias")
        w13 = self.experts_w13.new_empty((self._local_experts, cfg.hidden_size, 2 * cfg.moe_intermediate_size))
        for local_id in range(self._local_experts):
            expert = weights.with_prefix(f"experts.{first_expert + local_id}.")
            gate, gate_scale = read_symmetric_w8a8_projection(expert, "w1")
            up, up_scale = read_symmetric_w8a8_projection(expert, "w3")
            width = cfg.moe_intermediate_size
            expert.copy(w13[local_id, :, :width], gate.t(), "w1.weight")
            expert.copy(w13[local_id, :, width:], up.t(), "w3.weight")
            expert.copy(self.experts_w13_scale[local_id, :width], gate_scale, "w1.weight_scale")
            expert.copy(self.experts_w13_scale[local_id, width:], up_scale, "w3.weight_scale")
        self.experts_w13 = kernels.format_cast_nz(w13)
        del w13

        w2 = self.experts_w2.new_empty((self._local_experts, cfg.moe_intermediate_size, cfg.hidden_size))
        for local_id in range(self._local_experts):
            expert = weights.with_prefix(f"experts.{first_expert + local_id}.")
            down, down_scale = read_symmetric_w8a8_projection(expert, "w2")
            expert.copy(w2[local_id], down.t(), "w2.weight")
            expert.copy(self.experts_w2_scale[local_id], down_scale, "w2.weight_scale")
        self.experts_w2 = kernels.format_cast_nz(w2)
        del w2
        if self.shared_experts is not None:
            self.shared_experts.load_weights(weights.with_prefix("shared_experts."), context)
            if self.gate.weight.device.type in ("npu", "privateuseone"):
                self._shared_stream = shared_expert_stream(self.gate.weight.device)

    def _run_routed(self, local: torch.Tensor, moe_batch: MiniMaxM3MoEBatch) -> torch.Tensor:
        from xllm.python import kernels

        cfg = self._cfg
        layout = moe_batch.layout
        topk = cfg.num_experts_per_tok
        if layout.valid_tokens and not moe_batch.is_dummy:
            weights, indices = kernels.moe_gate_routing(
                self.gate(local.float()),
                self.e_score_correction_bias,
                topk,
                1,
                1,
                True,
                routed_scaling_factor=1.0,
            )
        else:
            # Empty source ranks still participate in EP for remote tokens.
            weights = local.new_zeros((layout.shard_tokens, topk), dtype=torch.float32)
            indices = local.new_zeros((layout.shard_tokens, topk), dtype=torch.int32)
        group = moe_batch.mc2_group
        if group is not None:
            local = layout.pad_dispatch(local)
            weights = layout.pad_dispatch(weights)
            indices = layout.pad_dispatch(indices)
        output = kernels.ep_moe_w8a8(
            local,
            weights,
            indices,
            self.experts_w13,
            self.experts_w2,
            self.experts_w13_scale,
            self.experts_w2_scale,
            group_ep=group if group is not None else eager_moe_ep_group_name(local.device),
            ep_size=self._parallel.ep_size,
            ep_rank=self._parallel.ep_rank,
            num_experts=cfg.num_experts,
            x_active_mask=moe_batch.active_mask,
            swiglu_limit=cfg.swiglu_limit,
            use_all_to_all=group is None,
            swiglu_alpha=cfg.swiglu_alpha,
            swiglu_beta=cfg.swiglu_beta,
        )
        return output if group is None else output[: layout.shard_tokens]

    def forward(self, hidden: torch.Tensor, *, moe_batch: MiniMaxM3MoEBatch) -> torch.Tensor:
        layout = moe_batch.layout
        scale = self._cfg.routed_scaling_factor
        if self.shared_experts is None:
            output = self._run_routed(hidden, moe_batch).float() * scale
        else:
            # Shared weights are TP-sharded. Every rank contributes to all
            # tokens, including ranks that have no local routed rows.
            full = layout.gather(hidden)
            auxiliary = self._shared_stream
            if auxiliary is None:
                partial = self.shared_experts.forward_partial(full)
                routed = self._run_routed(hidden, moe_batch)
            else:
                # Keep collectives on the main stream in the same order
                # across ranks. Only the local shared projection overlaps EP.
                current = torch.npu.current_stream(full.device)
                auxiliary.wait_stream(current)
                full.record_stream(auxiliary)
                with torch.npu.stream(auxiliary):
                    partial = self.shared_experts.forward_partial(full)
                routed = self._run_routed(hidden, moe_batch)
                current.wait_stream(auxiliary)
                partial.record_stream(current)
            shared = layout.reduce_scatter(partial)
            output = torch.add(shared.float(), routed.float(), alpha=scale)
        output = output.to(hidden.dtype)
        output.masked_fill_(~moe_batch.active_mask[: layout.shard_tokens, None], 0)
        return output

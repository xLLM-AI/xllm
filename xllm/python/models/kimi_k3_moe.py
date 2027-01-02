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

from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
import xllm_kernel
from xllm_kernel.ops.gemm import grouped_matmul
from xllm_kernel.ops.moe import (
    moe_gating_top_k,
    moe_init_routing_v2,
    moe_token_unpermute,
)

from xllm.python import distributed
from xllm.python.layers import ColumnParallelLinear, RowParallelLinear
from xllm.python.model_executor.forward_context import get_forward_context, in_acl_graph
from xllm.python.models.deepseek_v32 import W8A8DynamicLinear

if TYPE_CHECKING:
    from collections.abc import Callable

    from xllm.python.layers.moe_parallel import TokenParallelLayout
    from xllm.python.model_loader.scoped_weight_loader import ScopedWeightLoader
    from xllm.python.models.kimi_k3 import KimiK3TextConfig, ParallelConfig


@dataclass(frozen=True)
class MoEExpertsConfig:
    num_experts: int
    hidden_size: int
    intermediate_size: int
    tp_size: int
    tp_rank: int
    ep_size: int = 1
    ep_rank: int = 0

    @property
    def num_local_experts(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def first_expert_id(self) -> int:
        return self.ep_rank * self.num_local_experts


@dataclass(frozen=True)
class MoETokenDispatchOutput:
    hidden_states: torch.Tensor
    group_list: torch.Tensor
    dynamic_scale: torch.Tensor | None


def _silu_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return xllm_kernel.dynamic_quant(xllm_kernel.silu_and_mul(x))


def _activation(config: KimiK3TextConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    if config.hidden_act == "silu":
        return xllm_kernel.silu_and_mul
    beta, linear_beta = config.activation_situ_beta, config.activation_situ_linear_beta

    def situ(tensor: torch.Tensor) -> torch.Tensor:
        gate, up = tensor.float().chunk(2, dim=-1)
        gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        if linear_beta is not None:
            up = linear_beta * torch.tanh(up / linear_beta)
        return (gate * up).to(dtype=tensor.dtype)

    return situ


@dataclass(frozen=True)
class FusedDispatchOutput(MoETokenDispatchOutput):
    expanded_token_indices: torch.Tensor
    routing_weights: torch.Tensor

    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return moe_token_unpermute(
            permuted_tokens=hidden_states,
            sorted_indices=self.expanded_token_indices.abs(),
            probs=self.routing_weights.to(hidden_states.dtype),
        )


@dataclass(frozen=True)
class AllToAllDispatchOutput(MoETokenDispatchOutput):
    input_splits: list[int]
    output_splits: list[int]
    topk_weights: torch.Tensor
    local_indices: torch.Tensor
    global_indices: torch.Tensor | None

    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.global_indices is not None:
            hidden_states = torch_npu.npu_moe_token_unpermute(
                permuted_tokens=hidden_states,
                sorted_indices=self.global_indices,
            )
        returned, handle = _async_all_to_all(
            hidden_states,
            self.input_splits,
            self.output_splits,
        )
        if handle is not None:
            handle.wait()
        return moe_token_unpermute(
            permuted_tokens=returned,
            sorted_indices=self.local_indices,
            probs=self.topk_weights,
        )


def _async_all_to_all(
    input_tensor: torch.Tensor,
    output_split_sizes: list[int],
    input_split_sizes: list[int],
) -> tuple[torch.Tensor, dist.Work | None]:
    group = distributed.get_process_group(input_tensor.device, "moe_ep")
    output = input_tensor.new_empty((sum(output_split_sizes), *input_tensor.shape[1:]))
    if not all(input_split_sizes) or not all(output_split_sizes):
        distributed.all_to_all_single_(
            output,
            input_tensor.contiguous(),
            group,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )
        return output, None
    handle = dist.all_to_all_single(
        output,
        input_tensor.contiguous(),
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
        async_op=True,
    )
    return output, handle


class FusedAllGatherTokenDispatcher:
    def __init__(self, config: MoEExpertsConfig, quantized: bool) -> None:
        self._num_experts = config.num_experts
        self._first_expert_id = config.first_expert_id
        self._num_local_experts = config.num_local_experts
        self._quantized = quantized

    def token_dispatch(
        self, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> FusedDispatchOutput:
        topk_ids = topk_ids.to(torch.int32)
        if self._num_local_experts != self._num_experts:
            local_mask = topk_ids.ge(self._first_expert_id) & topk_ids.lt(
                self._first_expert_id + self._num_local_experts
            )
            topk_weights = topk_weights * local_mask.to(topk_weights.dtype)
        (
            sorted_hidden_states,
            expanded_token_indices,
            expert_tokens,
            dynamic_scale,
        ) = moe_init_routing_v2(
            hidden_states,
            topk_ids,
            scale=None,
            expert_num=self._num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[
                self._first_expert_id,
                self._first_expert_id + self._num_local_experts,
            ],
            quant_mode=1 if self._quantized else -1,
        )
        expert_tokens = expert_tokens[: self._num_local_experts]
        return FusedDispatchOutput(
            sorted_hidden_states,
            expert_tokens.to(torch.int64),
            dynamic_scale if self._quantized else None,
            expanded_token_indices,
            topk_weights,
        )


class AllToAllTokenDispatcher:
    def __init__(
        self,
        config: MoEExpertsConfig,
        quantized: bool,
        device: torch.device,
    ) -> None:
        self._ep_size = config.ep_size
        self._num_experts = config.num_experts
        self._num_local_experts = config.num_local_experts
        self._first_expert_id = config.first_expert_id
        self._quantized = quantized
        if self._num_local_experts > 1:
            self._expert_ids_per_ep_rank = (
                torch.arange(self._num_experts, dtype=torch.int64, device=device) % self._num_local_experts
            )

    def token_dispatch(
        self, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> AllToAllDispatchOutput:
        topk_ids = topk_ids.to(torch.int64)

        local_counts = torch.histc(
            topk_ids.to(torch.float32),
            bins=self._num_experts,
            min=0,
            max=self._num_experts,
        )
        send_counts = local_counts.reshape(self._ep_size, self._num_local_experts).sum(dim=1)
        global_counts = distributed.all_gather(
            local_counts,
            dim=0,
            world_size=self._ep_size,
            group_name="moe_ep",
        ).reshape(self._ep_size, self._num_experts)
        local_slice = slice(self._first_expert_id, self._first_expert_id + self._num_local_experts)
        global_local_counts = global_counts[:, local_slice]
        input_splits, output_splits = (
            torch.stack((send_counts, global_local_counts.sum(dim=1))).to(device="cpu", dtype=torch.int64).tolist()
        )
        group_list = global_local_counts.sum(dim=0).to(torch.int64)

        permuted, reversed_local = torch_npu.npu_moe_token_permute(
            tokens=hidden_states,
            indices=topk_ids,
        )

        dynamic_scale = None
        scale_handle = None
        if self._quantized:
            permuted, dynamic_scale = xllm_kernel.dynamic_quant(permuted)
            dynamic_scale, scale_handle = _async_all_to_all(
                dynamic_scale,
                output_splits,
                input_splits,
            )
        grouped_hidden_states, token_handle = _async_all_to_all(
            permuted,
            output_splits,
            input_splits,
        )
        if scale_handle is not None:
            scale_handle.wait()
        if token_handle is not None:
            token_handle.wait()

        reversed_global = None
        if self._num_local_experts > 1:
            global_expert_indices = torch.repeat_interleave(
                self._expert_ids_per_ep_rank,
                global_local_counts.reshape(-1).to(torch.int64),
                output_size=grouped_hidden_states.shape[0],
            )
            grouped_hidden_states, reversed_global = torch_npu.npu_moe_token_permute(
                tokens=grouped_hidden_states,
                indices=global_expert_indices,
            )
            if dynamic_scale is not None:
                dynamic_scale, _ = torch_npu.npu_moe_token_permute(
                    tokens=dynamic_scale.unsqueeze(-1),
                    indices=global_expert_indices,
                )
                dynamic_scale = dynamic_scale.squeeze(-1)
        return AllToAllDispatchOutput(
            grouped_hidden_states,
            group_list,
            dynamic_scale,
            input_splits,
            output_splits,
            topk_weights,
            reversed_local,
            reversed_global,
        )


class RoutedExperts(nn.Module):
    def __init__(self, config: MoEExpertsConfig) -> None:
        super().__init__()
        self.config = config

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        config = self.config
        targets: dict[str, torch.Tensor] = dict(self.named_parameters(recurse=False))
        targets.update(self.named_buffers(recurse=False))
        if any(weights.has(key) or weights.has(key + ".weight") for key in targets):
            for key, target in targets.items():
                name = key if weights.has(key) else key + ".weight"
                value = weights.shard_value(weights.get_tensor(name), name, 0, config.ep_rank, config.ep_size)
                if key.startswith("w13_") and config.tp_size > 1:
                    gate, up = value.chunk(2, dim=1)
                    value = torch.cat(
                        [weights.shard_value(proj, name, 1, config.tp_rank, config.tp_size) for proj in (gate, up)],
                        dim=1,
                    )
                elif key == "w2_weight" or key == "w2_scale_bias":
                    value = weights.shard_value(value, name, 2, config.tp_rank, config.tp_size)
                weights.copy(target, value, name)
            return

        unquantized = "w13_weight_scale" not in targets
        projections = (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"))
        for local_id in range(config.num_local_experts):
            expert_id = config.first_expert_id + local_id
            for index, aliases in enumerate(projections):
                down = index == 2
                prefix = "w2_" if down else "w13_"
                for key, tensor in targets.items():
                    if not key.startswith(prefix):
                        continue
                    suffix = key[len(prefix) :]
                    target = tensor[local_id]
                    if not down:
                        target = target.chunk(2)[index]
                    name = f"{expert_id}.{aliases[0]}.{suffix}"
                    if not weights.has(name) and not (unquantized and weights.has(name + "_packed")):
                        name = f"{expert_id}.{aliases[1]}.{suffix}"
                    dim = int(down)
                    if unquantized and weights.has(name + "_packed"):
                        packed, scale = name + "_packed", name + "_scale"
                        shard = (dim, config.tp_rank, config.tp_size)
                        value = unpack_mxfp4(
                            weights.shard_value(weights.get_tensor(packed), packed, *shard),
                            weights.shard_value(weights.get_tensor(scale), scale, *shard),
                        )
                        weights.copy(target, value, packed)
                    elif key != "w2_weight_scale":
                        weights.load_tensor(target, name, dim=dim, rank=config.tp_rank, world_size=config.tp_size)
                    else:
                        weights.load_tensor(target, name)


@cache
def mxfp4_pairs(device: torch.device) -> torch.Tensor:
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32, device=device
    )
    return torch.stack((levels.repeat(16), levels.repeat_interleave(16)), dim=1)


def unpack_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    if (
        packed.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or scales.ndim != 2
        or packed.shape != (scales.shape[0], scales.shape[1] * 16)
    ):
        raise ValueError("Kimi MXFP4 expects 16 packed bytes per E8M0 scale")
    values = mxfp4_pairs(packed.device).index_select(0, packed.flatten().int()).view(*scales.shape, 32)
    values.mul_(torch.exp2(scales.float() - 127).unsqueeze(-1))
    return values.flatten(1).bfloat16()


class UnquantizedRoutedExperts(RoutedExperts):
    def __init__(
        self,
        config: MoEExpertsConfig,
        activation: Callable[[torch.Tensor], torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__(config)
        intermediate_per_rank = config.intermediate_size // config.tp_size
        self.activation = activation
        self.w13_weight = nn.Parameter(
            torch.empty(
                config.num_local_experts,
                2 * intermediate_per_rank,
                config.hidden_size,
                dtype=dtype,
                device=device,
            )
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                config.num_local_experts,
                config.hidden_size,
                intermediate_per_rank,
                dtype=dtype,
                device=device,
            )
        )

    def forward(
        self,
        dispatch_output: MoETokenDispatchOutput,
    ) -> torch.Tensor:
        hidden_states = dispatch_output.hidden_states
        if hidden_states.shape[0] == 0:
            return hidden_states
        gate_up = grouped_matmul(
            x=[hidden_states],
            weight=[self.w13_weight.transpose(-1, -2)],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=dispatch_output.group_list,
            output_dtype=hidden_states.dtype,
        )[0]
        activated = self.activation(gate_up)
        return grouped_matmul(
            x=[activated],
            weight=[self.w2_weight.transpose(-1, -2)],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=dispatch_output.group_list,
            output_dtype=hidden_states.dtype,
        )[0]


class FusedW4A8RoutedExperts(RoutedExperts):
    w13_weight_scale: torch.Tensor
    w13_scale_bias: torch.Tensor
    w2_weight_scale: torch.Tensor
    w2_scale_bias: torch.Tensor

    def __init__(
        self,
        config: MoEExpertsConfig,
        activation: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> None:
        super().__init__(config)
        experts = config.num_local_experts
        intermediate_per_rank = config.intermediate_size // config.tp_size
        self.activation = activation
        self.w13_weight = nn.Parameter(
            torch.empty(
                experts,
                intermediate_per_rank,
                config.hidden_size,
                dtype=torch.int8,
                device=device,
            ),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                experts,
                config.hidden_size // 2,
                intermediate_per_rank,
                dtype=torch.int8,
                device=device,
            ),
            requires_grad=False,
        )
        self.register_buffer(
            "w13_weight_scale",
            torch.empty(experts, 2 * intermediate_per_rank, 1, dtype=torch.float32, device=device),
        )
        self.register_buffer("w13_scale_bias", torch.empty_like(self.w13_weight_scale))
        self.register_buffer(
            "w2_weight_scale",
            torch.empty(experts, config.hidden_size, 1, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "w2_scale_bias",
            torch.empty(experts, config.hidden_size, 16 // config.tp_size, dtype=torch.float32, device=device),
        )

    def forward(
        self,
        dispatch_output: MoETokenDispatchOutput,
    ) -> torch.Tensor:
        hidden_states = dispatch_output.hidden_states
        if hidden_states.shape[0] == 0:
            return torch.empty(
                (0, self.config.hidden_size),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
        if dispatch_output.dynamic_scale is None:
            raise ValueError("W4A8 experts require dispatched token scales")

        gate_up = grouped_matmul(
            x=[hidden_states],
            weight=[self.w13_weight],
            scale=[self.w13_weight_scale],
            bias=[self.w13_scale_bias],
            per_token_scale=[dispatch_output.dynamic_scale],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=dispatch_output.group_list,
            output_dtype=torch.bfloat16,
        )[0]
        activated, activated_scale = self.activation(gate_up)
        return grouped_matmul(
            x=[activated],
            weight=[self.w2_weight],
            scale=[self.w2_weight_scale],
            bias=[self.w2_scale_bias],
            per_token_scale=[activated_scale],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=dispatch_output.group_list,
            output_dtype=torch.bfloat16,
        )[0]

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        if self.w13_weight.dtype == torch.int32:
            raise RuntimeError("Kimi K3 W4A8 experts are already packed")
        super().load_weights(weights)
        for weight, scale, bias in (
            (self.w13_weight, self.w13_weight_scale, self.w13_scale_bias),
            (self.w2_weight, self.w2_weight_scale, self.w2_scale_bias),
        ):
            weight.data = xllm_kernel.format_cast_nz(weight.transpose(1, 2).contiguous()).view(torch.int32).contiguous()
            bits = scale.transpose(1, 2).contiguous().cpu().view(torch.int32).to(torch.int64)
            scale.data = (bits & 0xFFFFFFFF).to(scale.device)
            bias.data = bias.transpose(1, 2).contiguous().sum(1)


def build_projection(
    config: KimiK3TextConfig,
    out_features: int,
    device: torch.device,
    *,
    in_features: int | None = None,
    replicated: bool = False,
) -> nn.Module:
    if in_features is None:
        in_features = config.hidden_size
    if config.uses_quantized_weights:
        return W8A8DynamicLinear(in_features, out_features, device)
    return ColumnParallelLinear(
        in_features, out_features, 1 if replicated else config.parallel.tp_size, dtype=config.dtype, device=device
    )


def load_projection(
    module: nn.Module,
    weights: ScopedWeightLoader,
    source: str | tuple[str, ...],
    parallel: ParallelConfig | None = None,
) -> None:
    shard_dim = 1 if source == "down_proj" else 0
    rank, size = (parallel.tp_rank, parallel.tp_size) if parallel else (0, 1)
    names = (source,) if isinstance(source, str) else source
    keys = tuple(f"{name}.weight" for name in names)
    weight = module.get_parameter("weight")
    if len(keys) == 1:
        weights.load_tensor(weight, keys[0], dim=shard_dim, rank=rank, world_size=size)
    else:
        weights.load_fused(weight, keys, "+".join(keys), rank, size)
    if isinstance(module, W8A8DynamicLinear):
        for suffix in ("weight_scale", "weight_offset"):
            values: list[torch.Tensor] = []
            sources = tuple(f"{name}.{suffix}" for name in names)
            for key in sources:
                tensor = weights.get_tensor(key)
                if shard_dim == 0:
                    tensor = weights.shard_value(tensor, key, 0, rank, size)
                values.append(tensor.unsqueeze(-1) if tensor.ndim == 1 else tensor)
            weights.copy(
                getattr(module, suffix), values[0] if len(values) == 1 else torch.cat(values), "+".join(sources)
            )
    if isinstance(module, (W8A8DynamicLinear, RowParallelLinear)):
        module.process_weights_after_loading()


class KimiK3MLP(nn.Module):
    def __init__(
        self,
        config: KimiK3TextConfig,
        device: torch.device,
        *,
        shared: bool = False,
    ) -> None:
        super().__init__()
        parallel, dtype = config.parallel, config.dtype
        intermediate_size = (
            cast("int", config.moe_intermediate_size) * config.num_shared_experts
            if shared
            else config.intermediate_size
        )
        size = intermediate_size // parallel.tp_size
        self.parallel = parallel
        self.gate_up_proj = build_projection(config, 2 * size, device)
        if config.uses_quantized_weights:
            self.down_proj = W8A8DynamicLinear(size, config.hidden_size, device)
        else:
            self.down_proj = RowParallelLinear(
                size,
                config.hidden_size,
                parallel.tp_size,
                dtype=dtype,
                device=device,
                reduce_results=False,
            )
        self.activation = _activation(config)

    def forward(self, hidden_states: torch.Tensor, layout: TokenParallelLayout | None) -> torch.Tensor:
        projected = self.gate_up_proj(layout.gather(hidden_states) if layout is not None else hidden_states)
        activated = self.activation(projected)
        output = self.down_proj(activated)
        if layout is not None:
            return layout.reduce_scatter(output)
        if self.parallel.tp_size > 1:
            distributed.all_reduce_(output)
        return output

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        load_projection(self.gate_up_proj, weights, ("gate_proj", "up_proj"), self.parallel)
        load_projection(self.down_proj, weights, "down_proj", self.parallel)


class KimiK3MoE(nn.Module):
    def __init__(
        self,
        config: KimiK3TextConfig,
        device: torch.device,
    ) -> None:
        super().__init__()

        parallel, dtype = config.parallel, config.dtype
        tp_size, tp_rank = parallel.tp_size, parallel.tp_rank
        quantized = config.uses_quantized_weights
        num_experts = int(config.num_experts)
        hidden_size = config.hidden_size
        routed_hidden_size = int(config.routed_expert_hidden_size)
        ep_size = parallel.ep_size
        moe_tp_size = parallel.moe_tp_size
        ep_rank, moe_tp_rank = (0, tp_rank) if ep_size == 1 else divmod(parallel.rank, moe_tp_size)
        experts_config = MoEExpertsConfig(
            num_experts=num_experts,
            hidden_size=routed_hidden_size,
            intermediate_size=int(config.moe_intermediate_size),
            tp_size=moe_tp_size,
            tp_rank=moe_tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
        )
        if quantized:
            if config.hidden_act == "situ":
                from xllm_kernel.ops.activation.situ import situ_quant

                quant_act = partial(
                    situ_quant, beta=config.activation_situ_beta, linear_beta=config.activation_situ_linear_beta
                )
            else:
                quant_act = _silu_quant

            experts: RoutedExperts = FusedW4A8RoutedExperts(experts_config, quant_act, device)
        else:
            experts = UnquantizedRoutedExperts(experts_config, _activation(config), dtype, device)

        self.gate = nn.Linear(hidden_size, num_experts, bias=False, dtype=dtype, device=device)
        self.gate.e_score_correction_bias = nn.Parameter(torch.zeros(num_experts, dtype=dtype, device=device))
        self.experts = experts
        self.shared_experts = KimiK3MLP(config, device, shared=True) if config.num_shared_experts else None
        self.route = partial(
            moe_gating_top_k,
            k=config.num_experts_per_token,
            k_group=config.topk_group if config.use_grouped_topk else 1,
            group_count=config.num_expert_group if config.use_grouped_topk else 1,
            group_select_mode=1,
            renorm=int(config.moe_renormalize),
            norm_type=int(config.moe_router_activation_func == "sigmoid"),
            routed_scaling_factor=config.routed_scaling_factor,
            eps=1e-20,
        )
        self.decode_dispatcher = FusedAllGatherTokenDispatcher(experts_config, quantized)
        self.prefill_dispatcher = None
        if tp_size > 1 and moe_tp_size == 1:
            self.prefill_dispatcher = AllToAllTokenDispatcher(experts_config, quantized, device)
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self.dp_size = parallel.dp_size
        self.ep_size = ep_size
        self.moe_tp_size = moe_tp_size
        projection = (
            partial(W8A8DynamicLinear, device=device)
            if quantized
            else partial(nn.Linear, bias=False, dtype=dtype, device=device)
        )
        self.routed_expert_down_proj = projection(hidden_size, routed_hidden_size)
        self.routed_expert_up_proj = projection(routed_hidden_size, hidden_size)
        self.routed_expert_norm = (
            nn.RMSNorm(
                routed_hidden_size,
                eps=config.rms_norm_eps,
                dtype=dtype,
                device=device,
            )
            if config.latent_moe_use_norm
            else None
        )

    def load_weights(self, checkpoint: ScopedWeightLoader) -> None:
        for key, target in (
            ("gate.weight", self.gate.weight),
            ("gate.e_score_correction_bias", self.gate.e_score_correction_bias),
        ):
            checkpoint.copy(target, checkpoint.get_tensor(key)[: target.shape[0]], key)
        if self.routed_expert_norm is not None:
            checkpoint.load_tensor(self.routed_expert_norm.weight, "routed_expert_norm.weight")
        for projection in ("routed_expert_down_proj", "routed_expert_up_proj"):
            load_projection(getattr(self, projection), checkpoint, projection)
        if self.shared_experts is not None:
            self.shared_experts.load_weights(checkpoint.with_prefix("shared_experts."))

        self.experts.load_weights(checkpoint.with_prefix("experts."))

    def _eager_dispatch(self, hidden_states: torch.Tensor, layout: TokenParallelLayout | None) -> tuple[bool, int]:
        context = get_forward_context()
        metadata = context.metadata
        if self.dp_size == 1:
            return metadata.has_initial_state is not None or hidden_states.shape[
                0
            ] > metadata.q_cu_seq_lens.numel() - 1, 0
        cached = cast("tuple[bool, int] | None", context.layer_shared_cache.get(KimiK3MoE))
        if cached is not None:
            return cached
        if self.prefill_dispatcher is not None:
            tokens = metadata.raw_dp_execution_token_counts or metadata.dp_execution_token_counts
            sequences = metadata.dp_sequence_counts
            if (
                len(tokens) != self.dp_size
                or len(sequences) != self.dp_size
                or any(t > n for t, n in zip(tokens, sequences))
            ):
                context.layer_shared_cache[KimiK3MoE] = (True, 0)
                return True, 0
        num_tokens = layout.num_tokens if layout is not None else hidden_states.shape[0]
        counts = metadata.dp_execution_token_counts
        if counts:
            if len(counts) != self.dp_size or min(counts) < 0:
                raise ValueError("Kimi MoE requires one nonnegative token count per DP rank")
            padded = max(counts)
        else:
            local = torch.tensor([num_tokens], dtype=torch.int64, device=hidden_states.device)
            padded = int(distributed.all_gather(local, 0, self.ep_size, "moe_ep").max().item())
        if self.prefill_dispatcher is not None:
            padded = max(padded, num_tokens)
            padded += -padded % self.tp_size
        context.layer_shared_cache[KimiK3MoE] = (False, padded)
        return False, padded

    def forward(
        self,
        hidden_states: torch.Tensor,
        layout: TokenParallelLayout | None = None,
    ) -> torch.Tensor:
        ep = self.ep_size > 1
        graph = ep and in_acl_graph()
        prefill = self.prefill_dispatcher
        dispatch_local, padded = self._eager_dispatch(hidden_states, layout) if ep and not graph else (False, 0)
        dispatcher = cast("AllToAllTokenDispatcher", prefill) if dispatch_local else self.decode_dispatcher
        reduce_ep = ep and not dispatch_local
        gather = reduce_ep and self.dp_size > 1
        if layout is not None and not dispatch_local:
            hidden_states = layout.gather(hidden_states)
        num_tokens = hidden_states.shape[0]
        router_logits = self.gate(hidden_states)
        routed_input = self.routed_expert_down_proj(hidden_states)
        if gather:
            compact = graph and prefill is not None
            partition = not graph and prefill is not None
            size, group = (self.dp_size, "dp") if compact else (self.ep_size, "moe_ep")
            if padded > num_tokens:
                padding = (0, 0, 0, padded - num_tokens)
                routed_input = F.pad(routed_input, padding)
                router_logits = F.pad(router_logits, padding)
            if partition:
                tokens_per_rank = padded // self.tp_size
                routed_input = routed_input.narrow(0, self.tp_rank * tokens_per_rank, tokens_per_rank)
                router_logits = router_logits.narrow(0, self.tp_rank * tokens_per_rank, tokens_per_rank)
            routed_input = distributed.all_gather(routed_input, 0, size, group)
            router_logits = distributed.all_gather(router_logits, 0, size, group)
        topk_weights, topk_ids, _ = self.route(router_logits, bias=self.gate.e_score_correction_bias.to(router_logits))
        dispatch = dispatcher.token_dispatch(routed_input, topk_ids, topk_weights)
        routed = dispatch.combine(self.experts(dispatch))
        if gather:
            if compact:
                distributed.all_reduce_(routed, "tp")
            routed = distributed.reduce_scatter(routed, size, group)
            if partition:
                routed = distributed.all_gather(routed, 0, self.tp_size, "tp")
            routed = routed[:num_tokens]
        elif reduce_ep:
            distributed.all_reduce_(routed, "moe_ep")
        if self.moe_tp_size > 1:
            distributed.all_reduce_(routed, "tp" if self.ep_size == 1 else "moe_tp")
        if self.routed_expert_norm is not None:
            routed = self.routed_expert_norm(routed)
        output = self.routed_expert_up_proj(routed)
        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states, layout if dispatch_local else None)
        return layout.shard(output) if layout is not None and not dispatch_local else output

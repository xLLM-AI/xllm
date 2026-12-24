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

"""Qwen3-MoE on the Python model path.

Qwen3-MoE is the dense Qwen3 stack with its feed-forward block replaced by
routed experts: a replicated router selects ``num_experts_per_tok`` of
``num_experts`` and their outputs are summed, with no shared expert. Attention
is unchanged, so this module reuses the dense model's attention and its
forward, and adds the three things that differ -- the routing config, the
sparse block, and the checkpoint layout, which stores one tensor per expert
rather than one stacked tensor per layer.

Experts are split two ways: the expert-parallel group takes a contiguous range
of whole experts, and within that range the MoE tensor-parallel group takes a
slice of each expert's intermediate dimension. Either way a rank computes a
partial sum and the groups reduce once per layer, which keeps the routing
decision identical on every rank without exchanging tokens. Either MoE group can
span the data-parallel ranks, so the block gathers the DP tokens before routing
and scatters them back after the reduction, which leaves every reduced partial
covering the same rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from xllm.python import kernels
from xllm.python.layers.npu.grouped_moe import NpuGroupedMoE
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader
from xllm.python.models.base import pick_config_value
from xllm.python.models.qwen3 import Qwen3CausalLMBase, Qwen3Config, Qwen3DecoderLayer


@dataclass
class Qwen3MoeConfig(Qwen3Config):
    """The dense Qwen3 config plus the fields that describe expert routing."""

    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    moe_tp_size: int = 1
    moe_tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Qwen3MoeConfig:
        cfg = super().from_dict(d, parallel_config)

        cfg.num_experts = int(pick_config_value(d, "num_experts", "n_routed_experts", default=0))
        cfg.num_experts_per_tok = int(pick_config_value(d, "num_experts_per_tok", "num_experts_per_token", default=0))
        cfg.moe_intermediate_size = int(pick_config_value(d, "moe_intermediate_size", default=0))
        cfg.norm_topk_prob = bool(pick_config_value(d, "norm_topk_prob", default=True))
        cfg.decoder_sparse_step = int(pick_config_value(d, "decoder_sparse_step", default=1))
        cfg.mlp_only_layers = tuple(int(layer_id) for layer_id in pick_config_value(d, "mlp_only_layers", default=[]))
        cfg.moe_tp_size = int(pick_config_value(parallel_config, "moe_tp_size", default=cfg.tp_size * cfg.dp_size))
        cfg.moe_tp_rank = int(
            pick_config_value(parallel_config, "moe_tp_rank", default=cfg.dp_rank * cfg.tp_size + cfg.tp_rank)
        )
        cfg.ep_size = int(pick_config_value(parallel_config, "ep_size", default=1))
        cfg.ep_rank = int(pick_config_value(parallel_config, "ep_rank", default=0))
        if not 0 < cfg.num_experts_per_tok <= cfg.num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")
        if cfg.moe_intermediate_size <= 0:
            raise ValueError("moe_intermediate_size must be positive")
        if not 0 <= cfg.moe_tp_rank < cfg.moe_tp_size:
            raise ValueError("moe_tp_rank must be in [0, moe_tp_size)")
        if cfg.moe_intermediate_size % cfg.moe_tp_size:
            raise ValueError("moe_intermediate_size must be divisible by moe_tp_size")
        if not 0 <= cfg.ep_rank < cfg.ep_size:
            raise ValueError("ep_rank must be in [0, ep_size)")
        if cfg.num_experts % cfg.ep_size:
            raise ValueError("num_experts must be divisible by ep_size")
        if cfg.moe_tp_size * cfg.ep_size != cfg.tp_size * cfg.dp_size:
            raise ValueError(
                "the Python Qwen3-MoE needs the MoE group to span exactly the attention's "
                "tensor- and data-parallel ranks (moe_tp_size * ep_size == tp_size * dp_size); "
                "a parallel context split is not supported"
            )
        return cfg

    def load_context(self) -> ParallelLoadContext:
        return ParallelLoadContext.from_config(self)


class Qwen3MoeSparseBlock(NpuGroupedMoE):
    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        weights.load_tensor(self.gate.weight, "gate.weight")
        rank, world = context.moe_tp_rank, context.moe_tp_size
        for local in range(self.w13.size(0)):
            expert = weights.with_prefix(f"experts.{self.start_expert + local}.")
            expert.load_fused(
                self.w13[local].T, ["gate_proj.weight", "up_proj.weight"], "gate_up_proj.weight", rank, world
            )
            expert.load_tensor(self.w2[local].T, "down_proj.weight", dim=1, rank=rank, world_size=world)

    def process_weights_after_loading(self) -> None:
        """Re-lay the loaded experts in the grouped matmul's internal format.

        The grouped matmul reads fractal-NZ weights, while loading leaves them
        in ND. Each weight is staged and its loaded allocation released before
        the cast, as the DeepSeek-V3.2 and GLM5-Next expert loaders do: capture
        rejects an NZ tensor that still shares storage with a live ND one.
        """
        for parameter in (self.w13, self.w2):
            staged = parameter.data.clone()
            parameter.data = torch.empty(0, dtype=parameter.dtype, device=parameter.device)
            parameter.data = kernels.format_cast_nz(staged)
            del staged


class Qwen3MoeDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, cfg: Qwen3MoeConfig, layer_id: int, device: torch.device) -> None:
        step = cfg.decoder_sparse_step
        routed = step > 0 and (layer_id + 1) % step == 0 and layer_id not in cfg.mlp_only_layers
        if routed and cfg.dtype != torch.bfloat16:
            raise NotImplementedError("the Python Qwen3-MoE experts support BF16 only")
        super().__init__(cfg, layer_id, device, mlp=Qwen3MoeSparseBlock(cfg, device) if routed else None)


class Qwen3MoeForCausalLM(Qwen3CausalLMBase):
    config_cls: type[Qwen3Config] = Qwen3MoeConfig
    decoder_layer_type: type[Qwen3DecoderLayer] = Qwen3MoeDecoderLayer


__all__: Sequence[str] = (
    "Qwen3MoeConfig",
    "Qwen3MoeDecoderLayer",
    "Qwen3MoeForCausalLM",
    "Qwen3MoeSparseBlock",
)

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

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from xllm.python.layers.linear import RowParallelLinear
from xllm.python.layers.qwen3_5.common import Qwen3_5GatedDeltaNetConfig
from xllm.python.model_loader import ParallelLoadContext, ScopedWeightLoader


class Qwen3_5GatedDeltaNetBase(nn.Module, ABC):
    conv_channels_last = False
    out_proj: RowParallelLinear
    dt_bias: nn.Parameter

    def __init__(self, cfg: Qwen3_5GatedDeltaNetConfig, layer_id: int, device: torch.device) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.num_k_heads = cfg.linear_num_key_heads // cfg.tp_size
        self.num_v_heads = cfg.linear_num_value_heads // cfg.tp_size
        self.key_head_dim = cfg.linear_key_head_dim
        self.value_head_dim = cfg.linear_value_head_dim
        self.value_dim = self.num_v_heads * self.value_head_dim
        self.conv_dim = 2 * self.num_k_heads * self.key_head_dim + self.value_dim
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32, device=device))
        self.norm_weight = nn.Parameter(torch.ones(self.value_head_dim, dtype=cfg.dtype, device=device))
        shape = (self.conv_dim, cfg.linear_conv_kernel_dim)
        self.conv1d_weight = nn.Parameter(
            torch.empty(shape[::-1] if self.conv_channels_last else shape, dtype=cfg.dtype, device=device)
        )

    @abstractmethod
    def _input_projection_weight_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def load_weights(self, state: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        rank, tp = context.tp_rank, context.tp_size
        qkv, z, b, a = self._input_projection_weight_views()

        def local_qkv(name: str) -> torch.Tensor:
            weight = state.get_tensor(name)
            if tp == 1:
                return weight
            key_dim = self.num_k_heads * self.key_head_dim * tp
            parts = torch.split(weight, [key_dim, key_dim, self.value_dim * tp])
            return torch.cat([state.shard_value(part, name, 0, rank, tp) for part in parts])

        state.copy(qkv, local_qkv("in_proj_qkv.weight"), "in_proj_qkv.weight")
        conv = local_qkv("conv1d.weight").squeeze(1)
        state.copy(self.conv1d_weight, conv.t().contiguous() if self.conv_channels_last else conv, "conv1d.weight")
        for target, name in (
            (z, "in_proj_z.weight"),
            (b, "in_proj_b.weight"),
            (a, "in_proj_a.weight"),
            (self.A_log, "A_log"),
            (self.dt_bias, "dt_bias"),
        ):
            state.load_tensor(target, name, dim=0, rank=rank, world_size=tp)
        state.load_tensor(self.norm_weight, "norm.weight")
        state.load_tensor(self.out_proj.weight, "out_proj.weight", dim=1, rank=rank, world_size=tp)
        self.out_proj.process_weights_after_loading()

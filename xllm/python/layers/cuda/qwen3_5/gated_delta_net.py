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

"""CUDA-native Qwen3.5 gated delta network composition."""

from __future__ import annotations

import torch
import torch.nn as nn
import xllm_kernel

from xllm.python.layers.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.qwen3_5.common import Qwen3_5GatedDeltaNetConfig
from xllm.python.layers.qwen3_5.gated_delta_net import Qwen3_5GatedDeltaNetBase
from xllm.python.model_executor.forward_context import get_forward_context


class CudaQwen3_5GatedDeltaNet(Qwen3_5GatedDeltaNetBase):
    """CUDA-owned Qwen3.5 gated delta network."""

    def __init__(
        self,
        cfg: Qwen3_5GatedDeltaNetConfig,
        layer_id: int,
        device: torch.device,
    ) -> None:
        super().__init__(cfg, layer_id, device)
        self.norm_eps = cfg.rms_norm_eps

        self.in_proj_qkv = ColumnParallelLinear(
            cfg.hidden_size,
            self.conv_dim,
            cfg.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        self.in_proj_z = ColumnParallelLinear(
            cfg.hidden_size,
            self.value_dim,
            cfg.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        self.in_proj_b = ColumnParallelLinear(
            cfg.hidden_size,
            self.num_v_heads,
            cfg.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        self.in_proj_a = ColumnParallelLinear(
            cfg.hidden_size,
            self.num_v_heads,
            cfg.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=cfg.dtype, device=device))
        self.out_proj = RowParallelLinear(
            self.value_dim,
            cfg.hidden_size,
            cfg.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        self.gdn_prefill_backend = xllm_kernel.resolve_gdn_prefill_backend()

    def _input_projection_weight_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.in_proj_qkv.weight, self.in_proj_z.weight, self.in_proj_b.weight, self.in_proj_a.weight

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        ctx = get_forward_context()
        metadata = ctx.metadata
        state_indices = metadata.linear_state_indices
        if state_indices is None:
            raise RuntimeError("linear_state_indices are required by Qwen3.5")
        has_initial_state = metadata.has_initial_state
        cache = ctx.layer_caches[self.layer_id]
        conv_state, ssm_state = cache.conv, cache.ssm
        if conv_state is None or ssm_state is None:
            raise RuntimeError(f"linear-attention cache is missing for layer {self.layer_id}")
        if conv_state.ndim != 3 or self.conv_dim not in conv_state.shape[1:]:
            raise ValueError("CUDA Qwen3.5 conv cache has an unexpected shape")

        state_indices = state_indices.to(device=hidden.device, dtype=torch.int32)
        mixed_qkv = self.in_proj_qkv(hidden)
        z = self.in_proj_z(hidden).view(-1, self.num_v_heads, self.value_head_dim)
        a = self.in_proj_a(hidden)
        b = self.in_proj_b(hidden)
        if has_initial_state is not None:
            has_initial_state = has_initial_state.to(device=hidden.device, dtype=torch.bool)
            cu_seqlens = metadata.q_cu_seq_lens
            mixed_qkv = xllm_kernel.causal_conv1d_prefill(
                mixed_qkv, self.conv1d_weight, conv_state, state_indices, has_initial_state, cu_seqlens
            )
            non_null_state = state_indices > 0
            cache_indices = state_indices.to(torch.long)
            null_state = ssm_state[0].clone()
            initial_state = ssm_state.index_select(0, cache_indices).float()
            initial_state = torch.where((non_null_state & has_initial_state)[:, None, None, None], initial_state, 0.0)
            q, k, v, g, beta = xllm_kernel.fused_gdn_prefill_post_conv(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                a_log=self.A_log,
                dt_bias=self.dt_bias,
                num_key_heads=self.num_k_heads,
                key_head_dim=self.key_head_dim,
                value_head_dim=self.value_head_dim,
            )
            output, final_state = xllm_kernel.chunk_gated_delta_rule(
                q, k, v.contiguous(), g, beta, initial_state, cu_seqlens, self.gdn_prefill_backend
            )
            del q, k, v, g, beta, initial_state
            token_mask = torch.repeat_interleave(non_null_state, cu_seqlens.diff(), output_size=mixed_qkv.size(0))
            output = torch.where(token_mask[:, None, None], output, 0.0)
            ssm_state.index_copy_(0, cache_indices, final_state.to(ssm_state.dtype))
            ssm_state[0].copy_(null_state)
            del final_state, null_state
        else:
            mixed_qkv = xllm_kernel.causal_conv1d_decode(mixed_qkv, self.conv1d_weight, conv_state, state_indices)
            output = xllm_kernel.fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv.contiguous(),
                a.contiguous(),
                b.contiguous(),
                self.A_log,
                self.dt_bias,
                ssm_state,
                state_indices.contiguous(),
                self.key_head_dim**-0.5,
            )
            output = output.view(-1, self.num_v_heads, self.value_head_dim)
        del mixed_qkv, a, b
        output = xllm_kernel.rms_norm_gated(output, z, self.norm_weight, self.norm_eps)
        return self.out_proj(output.reshape(-1, self.value_dim))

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
from functools import cached_property, partial
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from xllm_kernel.ops.attention.gdn import causal_conv1d_prefill
from xllm_kernel.ops.attention.kda import causal_conv1d_update_v2, chunk_kda_fwd, recurrent_kda
from xllm_kernel.ops.normalization import l2_norm

from xllm.python.attention.backend import AttentionMetadata, resolve_linear_state_io_indices
from xllm.python.layers import ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.attention import KdaAttention
from xllm.python.layers.kda import KdaForgetGate
from xllm.python.model_executor.forward_context import get_forward_context
from xllm.python.models.kimi_k3_moe import build_projection, load_projection

if TYPE_CHECKING:
    from xllm.python.model_loader import ScopedWeightLoader
    from xllm.python.models.kimi_k3 import KimiK3TextConfig

_L2NORM_EPS = 1e-6


@dataclass
class KimiK3KDAMetadata:
    q_cu_seq_lens: torch.Tensor | list[int]
    state_indices: torch.Tensor
    initial_slots: torch.Tensor | None = None
    reset_mask: torch.Tensor | None = None
    conv_state_indices_host: list[int] | None = None
    conv_initial_state_mode_host: list[int] | None = None
    restore: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def build(cls, raw: AttentionMetadata) -> KimiK3KDAMetadata:
        read_indices, write_indices = resolve_linear_state_io_indices(raw)
        if write_indices is None:
            raise RuntimeError("Kimi KDA requires framework linear-state slots")
        num_seqs = write_indices.numel()
        if write_indices.ndim != 1 or raw.q_cu_seq_lens.shape != (num_seqs + 1,):
            raise ValueError("Kimi KDA requires one state slot per sequence")
        if not (raw.is_prefill or raw.is_chunked_prefill):
            return cls(raw.q_cu_seq_lens, torch.where(write_indices > 0, write_indices, -1).int())
        if raw.has_initial_state is None or raw.has_initial_state.shape != (num_seqs,):
            raise RuntimeError("Kimi KDA prefill requires one initial-state flag per sequence")
        q_cu_seq_lens = list(raw.q_cu_seq_lens_host_values)
        if len(q_cu_seq_lens) != num_seqs + 1:
            raise RuntimeError("Kimi KDA prefill requires host query boundaries")
        has_initial_state = raw.has_initial_state.bool()
        modes = list(map(int, has_initial_state.tolist()))
        slots = write_indices.long()
        restore = reset_mask = None
        initial_slots = slots if any(modes) else None
        if initial_slots is not None:
            if read_indices is not write_indices:
                valid = (write_indices > 0) & has_initial_state
                initial_slots = torch.where(valid, read_indices, write_indices).long()
                restore = slots[valid], initial_slots[valid]
            if not all(modes):
                reset_mask = (~has_initial_state).view(-1, 1, 1, 1)
        return cls(
            q_cu_seq_lens,
            slots,
            initial_slots,
            reset_mask,
            write_indices.tolist(),
            modes,
            restore=restore,
        )

    @cached_property
    def recurrent_layout(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        slots = self.state_indices
        padding = slots < 0
        count = slots.numel()
        if count == 1:
            return (
                cast("torch.Tensor", self.q_cu_seq_lens).masked_fill(padding, 0),
                slots.clamp_min(0),
                padding,
                None,
                None,
            )
        # Pack live rows first and represent padding as empty sequences for recurrent_kda.
        positions = torch.arange(count, device=slots.device, dtype=torch.float32)
        order = torch.argsort(padding.float() * count + positions)
        counts = (~padding).cumsum(0, dtype=torch.int32)
        q_cu_seq_lens = torch.arange(count + 1, device=slots.device, dtype=torch.int32).minimum(counts[-1])
        return q_cu_seq_lens, slots.clamp_min(0).index_select(0, order), padding, order, (counts - 1).clamp_min(0)


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.bfloat16:
        return l2_norm(x, _L2NORM_EPS)
    x32 = x.contiguous().float()
    return (x32 * torch.rsqrt((x32 * x32).sum(-1, keepdim=True) + _L2NORM_EPS)).to(x.dtype)


class KimiK3KDAAttention(KdaAttention):
    activation = "silu"

    def __init__(
        self,
        config: KimiK3TextConfig,
        layer_id: int,
        device: torch.device,
    ) -> None:
        linear_attn_config = config.linear_attn_config
        tp_size, dtype = config.parallel.tp_size, config.dtype
        super().__init__(int(linear_attn_config["num_heads"]) // tp_size, int(linear_attn_config["head_dim"]), layer_id)
        hidden_size = config.hidden_size
        self.conv_size = int(linear_attn_config["short_conv_kernel_size"])
        lower_bound = linear_attn_config["gate_lower_bound"]
        self.parallel = config.parallel
        self.o_norm_eps = config.rms_norm_eps

        self.qkv_proj = build_projection(config, 3 * self.qkv_dim, device)
        self.g_proj = ColumnParallelLinear(hidden_size, self.qkv_dim, tp_size, dtype=dtype, device=device)
        self.b_proj = ColumnParallelLinear(hidden_size, self.num_heads, tp_size, dtype=dtype, device=device)
        self.f_a_proj = ColumnParallelLinear(hidden_size, self.head_dim, tp_size, dtype=dtype, device=device)
        self.forget_gate = KdaForgetGate(self.head_dim, self.num_heads, lower_bound).to(device=device, dtype=dtype)
        self.o_norm_weight = nn.Parameter(torch.empty(self.head_dim, dtype=dtype, device=device), requires_grad=False)
        self.o_proj = RowParallelLinear(
            self.qkv_dim,
            hidden_size,
            tp_size,
            dtype=dtype,
            device=device,
            reduce_results=False,
            use_checkpoint_layout=True,
        )

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        if self.conv_weight_t is not None:
            raise RuntimeError("Kimi KDA cannot reload weights after layout preparation")

        rank, size = self.parallel.tp_rank, self.parallel.tp_size
        conv_parts: list[torch.Tensor] = []
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            key = f"{name}.weight"
            value = weights.get_tensor(key)
            value = weights.shard_value(value, key, 0, rank, size)
            if value.ndim == 3:
                value = value.squeeze(1)
            if value.shape != (self.qkv_dim, self.conv_size):
                raise ValueError(f"Kimi KDA {key} has an incompatible convolution shape")
            conv_parts.append(value)
        num_heads = self.num_heads * size
        a_log = weights.get_tensor("A_log")
        if a_log.ndim == 4 and a_log.shape[:2] == (1, 1) and a_log.shape[-1] == 1:
            a_log = a_log.flatten()
        if a_log.ndim != 1 or a_log.numel() < num_heads:
            raise ValueError("Kimi KDA A_log must contain at least num_heads entries")
        a_log = weights.shard_value(a_log[:num_heads], "A_log", 0, rank, size)

        load = partial(weights.load_tensor, rank=rank, world_size=size)
        load_projection(self.qkv_proj, weights, ("q_proj", "k_proj", "v_proj"), self.parallel)
        load(self.forget_gate.f_b_proj.weight, "f_b_proj.weight", dim=0)
        for name in ("g_proj", "b_proj"):
            load(getattr(self, name).weight, f"{name}.weight", dim=0)
        load(self.f_a_proj.weight, "f_a_proj.weight")
        load(self.o_proj.weight, "o_proj.weight", dim=1)
        weights.copy(self.forget_gate.A_log, a_log, "A_log")
        load(self.forget_gate.dt_bias, "dt_bias", dim=0)
        load(self.o_norm_weight, "o_norm.weight")
        self.o_proj.process_weights_after_loading()
        self.conv_weight_t = torch.cat(conv_parts).t().contiguous().to(self.o_norm_weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.conv_weight_t is None:
            raise RuntimeError("Kimi KDA requires layout preparation before forward")
        context = get_forward_context()
        conv, state, stride = context.layer_caches[self.layer_id].fixed_linear_state()
        conv = conv[:, : self.conv_size - 1]
        state = state[::stride]
        if conv.shape[1:] != (self.conv_size - 1, 3 * self.qkv_dim):
            raise ValueError("Kimi KDA convolution state has an incompatible layout")
        if state.shape[1:] != (self.num_heads, self.head_dim, self.head_dim) or state.dtype != torch.float32:
            raise ValueError("Kimi KDA requires FP32 local-head VK state")
        metadata = context.layer_shared_cache.get(KimiK3KDAMetadata)
        if metadata is None:
            metadata = KimiK3KDAMetadata.build(context.metadata)
            context.layer_shared_cache[KimiK3KDAMetadata] = metadata
        num_seqs = metadata.state_indices.numel()
        if not num_seqs:
            return torch.zeros_like(hidden_states)
        mixed_qkv = self.qkv_proj(hidden_states)
        raw_gate = self.forget_gate.raw_projection(self.f_a_proj(hidden_states)).float()
        beta = self.b_proj(hidden_states).float().sigmoid()
        output_gate = self.g_proj(hidden_states).view_as(raw_gate)
        if isinstance(metadata.q_cu_seq_lens, list):
            core = self._prefill(mixed_qkv, raw_gate, beta, conv, state, metadata)
        elif num_seqs == hidden_states.shape[0]:
            core = self._recurrent(mixed_qkv, raw_gate, beta, conv, state, metadata)
        else:
            core = context.attention_backend.execute_linear(
                mixed_qkv.T.unsqueeze(0), beta.unsqueeze(0), raw_gate.unsqueeze(0), self
            )
        values = core.float()
        normed = values * torch.rsqrt((values * values).mean(-1, keepdim=True) + self.o_norm_eps)
        gated = normed * self.o_norm_weight.float() * output_gate.float().sigmoid()
        return self.o_proj(gated.to(core.dtype).reshape(hidden_states.shape[0], self.qkv_dim))

    def _recurrent(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        metadata: KimiK3KDAMetadata,
    ) -> torch.Tensor:
        q_cu_seq_lens, packed_slots, padding, order, restore = metadata.recurrent_layout
        output = causal_conv1d_update_v2(
            mixed_qkv,
            self.conv_weight_t.transpose(0, 1),
            conv_state,
            state_indices=metadata.state_indices,
            q_cu_seq_lens=metadata.q_cu_seq_lens,
        )
        mixed_qkv = output.masked_fill_(padding[:, None], 0)
        q, k, v = (x.reshape_as(raw_gate) for x in mixed_qkv.chunk(3, dim=-1))

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.contiguous() if order is None else tensor.index_select(0, order)

        gate = self.forget_gate
        output, _ = recurrent_kda(
            pack(q),
            pack(k),
            pack(v),
            pack(raw_gate),
            pack(beta),
            initial_state=recurrent_state,
            q_cu_seq_lens=q_cu_seq_lens,
            ssm_state_indices=packed_slots,
            a_log=gate.A_log,
            dt_bias=gate.dt_bias,
            inplace_final_state=True,
            use_gate_in_kernel=True,
            safe_gate=True,
            lower_bound=gate.safe_gate_lower_bound,
        )
        if restore is not None:
            output = output.index_select(0, restore)
        return output.masked_fill(padding.view(-1, 1, 1), 0).reshape(1, *v.shape)

    def _prefill(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        metadata: KimiK3KDAMetadata,
    ) -> torch.Tensor:
        if metadata.restore is not None:
            writes, reads = metadata.restore
            conv_state.index_copy_(0, writes, conv_state.index_select(0, reads))
        mixed_qkv = causal_conv1d_prefill(
            mixed_qkv,
            self.conv_weight_t,
            conv_state,
            metadata.q_cu_seq_lens,
            metadata.conv_state_indices_host,
            metadata.conv_initial_state_mode_host,
        )
        q, k, v = (x.reshape(1, *raw_gate.shape) for x in mixed_qkv.chunk(3, dim=-1))
        slots = metadata.state_indices
        if metadata.initial_slots is None:
            initial_state = recurrent_state.new_zeros((slots.numel(), *recurrent_state.shape[1:]))
        else:
            initial_state = recurrent_state.index_select(0, metadata.initial_slots)
            if metadata.reset_mask is not None:
                initial_state.masked_fill_(metadata.reset_mask, 0)

        gate = self.forget_gate
        output, final_state = chunk_kda_fwd(
            _l2norm(q),
            _l2norm(k),
            v.contiguous(),
            raw_gate.unsqueeze(0).contiguous(),
            beta.unsqueeze(0).contiguous(),
            initial_state=initial_state,
            q_cu_seq_lens=metadata.q_cu_seq_lens,
            use_gate_in_kernel=True,
            a_log=gate.A_log,
            dt_bias=gate.dt_bias,
            safe_gate=True,
            lower_bound=gate.safe_gate_lower_bound,
        )
        recurrent_state.index_copy_(0, slots, final_state)
        return output

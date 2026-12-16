# Copyright 2025-2026 The xLLM Authors.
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
"""KDA (Kernelized Delta Attention) linear-attention forward + state I/O."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention.kda import (
    causal_conv1d,
    causal_conv1d_update_v2,
    chunk_kda_fwd,
    recurrent_kda,
)
from xllm_kernel.ops.normalization import l2_norm

from xllm.python.model_executor.forward_context import get_forward_context, in_acl_graph

if TYPE_CHECKING:
    from xllm.python.attention.backend import LayerCache, SharedKVCacheLayout
    from xllm.python.layers.attention import KdaAttention


class KdaLinearAttentionMixin:
    """KDA linear-attention + speculative verify state I/O, mixed into NpuPagedAttentionBackend."""

    _linear_state_io_indices: tuple[torch.Tensor | None, torch.Tensor | None]
    _q_cu_seq_lens: list[int]
    _shared_kv_layout: SharedKVCacheLayout | None
    _kv_caches: list[LayerCache]
    _kda_checkpoint_stride: int | None
    _kda_checkpoint_offsets: torch.Tensor | None

    def _conv_ssm_indices(self, indices: torch.Tensor, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        layout = self._shared_kv_layout
        if layout is None:
            stride = cast("int", self._kda_checkpoint_stride)
            return indices, indices if stride == 1 else indices * stride
        slots = self._kv_caches[layer_id].linear_state_slots
        return (
            layout.linear_state_indices(indices, role="conv", slots=slots),
            layout.linear_state_indices(indices, role="ssm", slots=slots),
        )

    def execute_linear(
        self,
        mixed_qkv: torch.Tensor,
        beta: torch.Tensor,
        raw_gate_proj: torch.Tensor,
        layer: KdaAttention,
    ) -> torch.Tensor:
        metadata = get_forward_context().metadata
        layer_id = layer.layer_id
        layer_cache = self._kv_caches[layer_id]
        conv_cache = layer_cache.conv
        ssm_cache = layer_cache.ssm
        assert conv_cache is not None and ssm_cache is not None, (
            "execute_linear requires a linear-attention layer cache (conv/ssm)"
        )

        batch_size, _, seq_len = mixed_qkv.shape
        read_idx, idx = self._linear_state_io_indices
        has_initial_state = getattr(metadata, "has_initial_state", None)
        is_prefill = has_initial_state is not None
        if (
            not is_prefill
            and self._kda_checkpoint_offsets is not None
            and batch_size * seq_len > metadata.q_cu_seq_lens.numel() - 1
        ):
            return self._decode_with_state_checkpoints(mixed_qkv, beta, raw_gate_proj, layer)
        conv_weight = cast("torch.Tensor", layer.conv_weight_t)
        conv_state_len = conv_weight.shape[0] - 1
        forget_gate = layer.forget_gate
        head_dim = forget_gate.head_dim
        num_heads_local = forget_gate.num_heads
        gate_lb = forget_gate.safe_gate_lower_bound
        num_seqs = idx.shape[0] if idx is not None else batch_size
        flatten_graph_decode = (
            in_acl_graph() and not is_prefill and batch_size == 1 and num_seqs > 1 and seq_len == num_seqs
        )
        q_cu_seq_lens: list[int] = []
        if flatten_graph_decode:
            mixed_qkv = mixed_qkv.transpose(0, 2)
            batch_size, _, seq_len = mixed_qkv.shape
            beta = beta.transpose(0, 1)
            raw_gate_proj = raw_gate_proj.transpose(0, 1)
        elif num_seqs != batch_size:
            q_cu_seq_lens = self._q_cu_seq_lens
            if len(q_cu_seq_lens) != num_seqs + 1:
                raise RuntimeError("KDA query offsets must match the state rows")
        hidden_shape = (batch_size, seq_len, num_heads_local, head_dim)
        if idx is None:
            device = mixed_qkv.device
            conv_state = torch.zeros(
                batch_size,
                conv_state_len,
                conv_weight.shape[1],
                dtype=mixed_qkv.dtype,
                device=device,
            )
            ssm_state = torch.zeros(
                batch_size,
                num_heads_local,
                head_dim,
                head_dim,
                dtype=torch.float32,
                device=device,
            )
        else:
            conv_cache_base = conv_cache[:, :conv_state_len]
            conv_read_idx, ssm_read_idx = self._conv_ssm_indices(
                cast("torch.Tensor", read_idx).to(torch.int64), layer_id
            )
            if read_idx is idx:
                conv_write_idx, ssm_write_idx = conv_read_idx, ssm_read_idx
            else:
                conv_write_idx, ssm_write_idx = self._conv_ssm_indices(idx.to(torch.int64), layer_id)
            conv_state = conv_cache_base.index_select(0, conv_read_idx)
            ssm_state = ssm_cache.index_select(0, ssm_read_idx)
            if has_initial_state is not None:
                cold = ~has_initial_state.bool()
                conv_state.masked_fill_(cold.view(num_seqs, 1, 1), 0)
                ssm_state.masked_fill_(cold.view(num_seqs, 1, 1, 1), 0)
        inputs = mixed_qkv.transpose(1, 2).contiguous()
        convolved: torch.Tensor = causal_conv1d(
            inputs.flatten(0, 1) if q_cu_seq_lens else inputs,
            conv_weight,
            conv_state,
            q_cu_seq_lens,
            int(layer.activation == "silu"),
            int(not is_prefill),
        )
        query, key, value = convolved.view(batch_size, seq_len, 3, num_heads_local, head_dim).unbind(2)

        fuse_gate = gate_lb is not None and -5.0 <= gate_lb < 0.0
        g = (raw_gate_proj if fuse_gate else forget_gate.gate_from_raw(raw_gate_proj)).view(hidden_shape).float()
        gate_kwargs = (
            {
                "a_log": forget_gate.A_log.contiguous(),
                "dt_bias": forget_gate.dt_bias.contiguous(),
                "use_gate_in_kernel": True,
                "safe_gate": True,
                "lower_bound": gate_lb,
            }
            if fuse_gate
            else {}
        )
        if not is_prefill:
            q_tnd = query.reshape(-1, num_heads_local, head_dim).to(torch.bfloat16).contiguous()
            k_tnd = key.reshape(-1, num_heads_local, head_dim).to(torch.bfloat16).contiguous()
            v_tnd = value.reshape(-1, num_heads_local, head_dim).to(torch.bfloat16).contiguous()
            g_tnd = g.reshape(-1, num_heads_local, head_dim).contiguous()
            b_tnd = beta.reshape(-1, num_heads_local).contiguous()
            core_attn_out, final_state = recurrent_kda(
                q_tnd,
                k_tnd,
                v_tnd,
                g_tnd,
                b_tnd,
                initial_state=ssm_state,
                q_cu_seq_lens=metadata.q_cu_seq_lens,
                **gate_kwargs,
            )
            core_attn_out = core_attn_out.to(query.dtype).reshape(hidden_shape)
        else:
            core_attn_out, final_state = chunk_kda_fwd(
                l2_norm(query),
                l2_norm(key),
                value.to(torch.bfloat16).contiguous(),
                g.contiguous(),
                beta.contiguous(),
                initial_state=ssm_state,
                q_cu_seq_lens=q_cu_seq_lens or [0, seq_len],
                **gate_kwargs,
            )
            core_attn_out = core_attn_out.to(query.dtype)

        if idx is not None:
            conv_cache_base.index_copy_(0, conv_write_idx, conv_state)
            ssm_cache.index_copy_(0, ssm_write_idx, final_state.float().contiguous())
        if flatten_graph_decode:
            core_attn_out = core_attn_out.transpose(0, 1)
        return core_attn_out

    def _decode_with_state_checkpoints(
        self,
        mixed_qkv: torch.Tensor,
        beta: torch.Tensor,
        raw_gate_proj: torch.Tensor,
        layer: KdaAttention,
    ) -> torch.Tensor:
        metadata = get_forward_context().metadata
        idx = self._linear_state_io_indices[1]
        if idx is None:
            raise RuntimeError("KDA checkpoint decode requires linear-state slots")
        layer_id = layer.layer_id
        conv_weight = cast("torch.Tensor", layer.conv_weight_t)
        cache = self._kv_caches[layer_id]
        conv_cache = cast("torch.Tensor", cache.conv)
        ssm_cache = cast("torch.Tensor", cache.ssm)
        q_cu_seq_lens = metadata.q_cu_seq_lens
        num_seqs = q_cu_seq_lens.numel() - 1
        if (
            not num_seqs
            or len(self._q_cu_seq_lens) != num_seqs + 1
            or mixed_qkv.shape[0] != 1
            or self._q_cu_seq_lens[-1] != mixed_qkv.shape[2]
        ):
            raise ValueError("KDA checkpoint decode requires one query group per sequence")
        rows_per_seq = self._q_cu_seq_lens[1]
        if rows_per_seq <= 0 or any(offset != i * rows_per_seq for i, offset in enumerate(self._q_cu_seq_lens)):
            raise ValueError("KDA checkpoint decode requires fixed-width queries")
        if idx.numel() != num_seqs:
            raise ValueError("KDA checkpoint decode requires one state index per request")
        offsets = cast("torch.Tensor", self._kda_checkpoint_offsets)
        if offsets.numel() < rows_per_seq:
            raise RuntimeError("KDA SSM checkpoint capacity is smaller than the query width")
        nh, head_dim = raw_gate_proj.shape[-2:]
        required_conv_state_len = (conv_weight.shape[0] - 1) + (rows_per_seq - 1)
        if conv_cache.shape[1] < required_conv_state_len:
            raise RuntimeError("KDA conv checkpoint capacity is smaller than the query width")

        accepted_host = getattr(metadata, "num_accepted_tokens_host_values", ())
        if accepted_host and (
            len(accepted_host) != num_seqs or any(not 1 <= count <= rows_per_seq for count in accepted_host)
        ):
            raise ValueError("KDA accepted-token counts must be in [1, query width]")

        num_accepted_tokens = getattr(metadata, "num_accepted_tokens", None)
        if num_accepted_tokens is None:
            num_accepted_tokens = torch.ones_like(idx, dtype=torch.int32)
        elif num_accepted_tokens.shape != (num_seqs,):
            raise RuntimeError("KDA requires one accepted-token count per logical sequence")
        else:
            num_accepted_tokens = num_accepted_tokens.to(torch.int32).contiguous()

        idx32 = idx.to(torch.int32).contiguous()
        conv_idx32, ssm_base_idx32 = self._conv_ssm_indices(idx32, layer_id)
        ssm_state_indices = ssm_base_idx32.reshape(-1, 1) + offsets

        gate_arg = layer.forget_gate.gate_from_raw(raw_gate_proj).reshape(-1, nh, head_dim).contiguous()
        beta_flat = beta.reshape(-1, nh).contiguous()

        conv_input = mixed_qkv[0].t().contiguous()
        conv_out = causal_conv1d_update_v2(
            conv_input,
            conv_weight.t(),
            conv_cache,
            conv_idx32,
            q_cu_seq_lens,
            rows_per_seq,
            num_accepted_tokens,
            activation=layer.activation == "silu",
        )
        q, k, v = conv_out.view(-1, 3, nh, head_dim).to(torch.bfloat16).unbind(1)
        core_out, _ = recurrent_kda(
            q,
            k,
            v,
            gate_arg,
            beta_flat,
            initial_state=ssm_cache,
            q_cu_seq_lens=q_cu_seq_lens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            inplace_final_state=True,
        )
        return core_out.view_as(raw_gate_proj)

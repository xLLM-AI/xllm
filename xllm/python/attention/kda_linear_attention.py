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

from itertools import pairwise
from typing import TYPE_CHECKING, cast

import torch
from xllm_kernel.ops.attention.kda import causal_conv1d, causal_conv1d_update_v2, chunk_kda_fwd, recurrent_kda
from xllm_kernel.ops.normalization import l2_norm

from xllm.python.attention.backend import resolve_linear_state_io_indices
from xllm.python.model_executor.forward_context import in_acl_graph

if TYPE_CHECKING:
    from xllm.python.attention.backend import AttentionMetadata, LayerCache, SharedKVCacheLayout
    from xllm.python.layers.kda import KdaForgetGate


class KdaLinearAttentionMixin:
    """KDA linear-attention + speculative verify state I/O, mixed into NpuPagedAttentionBackend."""

    _kda_validated_query_shape: tuple[int, int] | None = None

    _shared_kv_layout: SharedKVCacheLayout | None
    _metadata: AttentionMetadata | None
    _kv_caches: list[LayerCache]
    _kda_checkpoint_stride: int | None
    _kda_checkpoint_offsets: dict[tuple[int, torch.device], torch.Tensor]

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
        layer_id: int,
        conv_weight: torch.Tensor,
        forget_gate: KdaForgetGate,
        activation: str,
        raw_gate_proj: torch.Tensor,
    ) -> torch.Tensor:
        metadata = self._metadata
        assert metadata is not None, "execute_linear called before prepare()"
        layer_cache = self._kv_caches[layer_id]
        conv_cache = layer_cache.conv
        ssm_cache = layer_cache.ssm
        assert conv_cache is not None and ssm_cache is not None, (
            "execute_linear requires a linear-attention layer cache (conv/ssm)"
        )

        batch_size, _, seq_len = mixed_qkv.shape
        read_idx, idx = resolve_linear_state_io_indices(metadata)
        has_initial_state = metadata.has_initial_state
        uses_recurrent_kda = has_initial_state is None
        if (
            uses_recurrent_kda
            and self._kda_checkpoint_stride is not None
            and self._kda_checkpoint_stride > 1
            and batch_size * seq_len > metadata.q_cu_seq_lens.numel() - 1
        ):
            if idx is None:
                raise RuntimeError("KDA checkpointing requires linear-state slots")
            return self._execute_checkpointed_kda(
                mixed_qkv,
                forget_gate,
                raw_gate_proj,
                beta,
                conv_weight,
                activation,
                layer_id,
            )
        conv_state_len = conv_weight.shape[0] - 1
        head_dim = forget_gate.head_dim
        num_heads_local = forget_gate.num_heads
        num_seqs = idx.shape[0] if idx is not None else batch_size
        requires_batch_transpose = (
            uses_recurrent_kda and batch_size == 1 and num_seqs > 1 and seq_len == num_seqs and in_acl_graph()
        )
        q_cu_list: list[int] = []
        if requires_batch_transpose:
            mixed_qkv = mixed_qkv.transpose(0, 2)
            batch_size, _, seq_len = mixed_qkv.shape
            beta = beta.transpose(0, 1)
            raw_gate_proj = raw_gate_proj.transpose(0, 1)
        elif num_seqs != batch_size:
            q_cu_list = list(metadata.q_cu_seq_lens_host_values)
            if len(q_cu_list) != num_seqs + 1:
                raise RuntimeError("KDA query offsets must match the state rows")
        hidden_shape = (batch_size, seq_len, -1, head_dim)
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
            inputs.flatten(0, 1) if q_cu_list else inputs,
            conv_weight,
            conv_state,
            q_cu_list,
            int(activation == "silu"),
            int(uses_recurrent_kda),
        )
        query, key, value = convolved.view(batch_size, seq_len, 3, num_heads_local, head_dim).unbind(2)

        gate_lb = forget_gate.safe_gate_lower_bound
        fuse_gate = gate_lb is not None and -5.0 <= gate_lb < 0.0
        g = (raw_gate_proj if fuse_gate else forget_gate.gate_from_raw(raw_gate_proj)).view(hidden_shape).float()
        _gate_kwargs = (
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
        if uses_recurrent_kda:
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
                cu_seqlens=metadata.q_cu_seq_lens,
                **_gate_kwargs,
            )
            core_attn_out = core_attn_out.reshape(hidden_shape)
        else:
            q_in = l2_norm(query)
            k_in = l2_norm(key)
            v_in = value.to(torch.bfloat16).contiguous()
            if q_cu_list:
                outputs: list[torch.Tensor] = []
                states: list[torch.Tensor] = []
                for sequence, (start, end) in enumerate(pairwise(q_cu_list)):
                    sel = slice(start, end)
                    output, state = chunk_kda_fwd(
                        q_in[:, sel].contiguous(),
                        k_in[:, sel].contiguous(),
                        v_in[:, sel].contiguous(),
                        g[:, sel].contiguous(),
                        beta[:, sel].contiguous(),
                        initial_state=ssm_state[sequence : sequence + 1],
                        cu_seqlens=[0, end - start],
                        **_gate_kwargs,
                    )
                    outputs.append(output)
                    states.append(state)
                core_attn_out = torch.cat(outputs, dim=1)
                final_state = torch.cat(states)
            else:
                core_attn_out, final_state = chunk_kda_fwd(
                    q_in,
                    k_in,
                    v_in,
                    g,
                    beta,
                    initial_state=ssm_state,
                    cu_seqlens=[0, seq_len],
                    **_gate_kwargs,
                )

        core_attn_out = core_attn_out.to(query.dtype)
        if idx is not None:
            conv_cache_base.index_copy_(0, conv_write_idx, conv_state)
            ssm_cache.index_copy_(0, ssm_write_idx, final_state.float().contiguous())
        if requires_batch_transpose:
            core_attn_out = core_attn_out.transpose(0, 1)
        return core_attn_out

    def _execute_checkpointed_kda(
        self,
        mixed_qkv: torch.Tensor,
        forget_gate: KdaForgetGate,
        raw_gate_proj: torch.Tensor,
        beta: torch.Tensor,
        conv_weight: torch.Tensor,
        activation: str,
        layer_id: int,
    ) -> torch.Tensor:
        metadata = cast("AttentionMetadata", self._metadata)
        idx = cast("torch.Tensor", metadata.linear_state_indices)
        cache = self._kv_caches[layer_id]
        conv_cache = cast("torch.Tensor", cache.conv)
        ssm_cache = cast("torch.Tensor", cache.ssm)
        device = mixed_qkv.device
        q_cu_seq_lens = metadata.q_cu_seq_lens
        num_seqs = q_cu_seq_lens.numel() - 1
        offsets = metadata.q_cu_seq_lens_host_values
        if not num_seqs or len(offsets) != num_seqs + 1 or mixed_qkv.shape[0] != 1 or offsets[-1] != mixed_qkv.shape[2]:
            raise ValueError("KDA checkpointing requires one query group per sequence")
        if idx.numel() != num_seqs:
            raise ValueError("KDA checkpointing requires one state index per request")
        rows_per_seq = offsets[1]
        if self._kda_validated_query_shape != (num_seqs, rows_per_seq):
            if any(offset != i * rows_per_seq for i, offset in enumerate(offsets)):
                raise ValueError("KDA checkpointing requires fixed-width queries")
            accepted_host = metadata.num_accepted_tokens_host_values
            if accepted_host and (
                len(accepted_host) != num_seqs or any(not 1 <= count <= rows_per_seq for count in accepted_host)
            ):
                raise ValueError("KDA accepted-token counts must be in [1, verify width]")
            self._kda_validated_query_shape = (num_seqs, rows_per_seq)
        checkpoint_stride = cast("int", self._kda_checkpoint_stride)
        if checkpoint_stride < rows_per_seq:
            raise RuntimeError("KDA SSM checkpoint capacity is smaller than the query width")
        if conv_cache.shape[1] < conv_weight.shape[0] + rows_per_seq - 2:
            raise RuntimeError("KDA conv checkpoint capacity is smaller than the query width")

        num_accepted_tokens = metadata.num_accepted_tokens
        if num_accepted_tokens is None:
            num_accepted_tokens = torch.ones_like(idx, dtype=torch.int32)
        elif num_accepted_tokens.shape != (num_seqs,):
            raise RuntimeError("KDA requires one accepted-token count per logical sequence")
        else:
            num_accepted_tokens = num_accepted_tokens.to(torch.int32).contiguous()

        gate = forget_gate.gate_from_raw(raw_gate_proj)
        head_dim = forget_gate.head_dim
        nh = forget_gate.num_heads
        idx32 = idx.to(torch.int32).contiguous()
        conv_idx32, ssm_base_idx32 = self._conv_ssm_indices(idx32, layer_id)
        # The kernel reads column accepted - 1 and writes each token's
        # checkpoint; the offsets are stride-shaped constants, only the
        # per-step slot ids vary.
        offsets_key = (checkpoint_stride, device)
        offsets = self._kda_checkpoint_offsets.get(offsets_key)
        if offsets is None:
            offsets = torch.arange(checkpoint_stride, dtype=torch.int32, device=device)
            self._kda_checkpoint_offsets[offsets_key] = offsets
        ssm_state_indices = ssm_base_idx32.reshape(-1, 1) + offsets

        conv_out: torch.Tensor = causal_conv1d_update_v2(
            mixed_qkv.squeeze(0).t(),
            conv_weight.t(),
            conv_cache,
            conv_idx32,
            q_cu_seq_lens,
            rows_per_seq,
            num_accepted_tokens,
            activation=activation == "silu",
        )
        q, k, v = conv_out.view(-1, 3, nh, head_dim).unbind(1)

        core_out, _ = recurrent_kda(
            q,
            k,
            v,
            gate.reshape(-1, nh, head_dim).contiguous(),
            beta.reshape(-1, nh).contiguous(),
            initial_state=ssm_cache,
            cu_seqlens=q_cu_seq_lens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            inplace_final_state=True,
        )
        return core_out.view(1, num_seqs * rows_per_seq, nh, head_dim)

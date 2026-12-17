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

"""Qwen3 dense causal LM (Python model executor target).

Architecture: fused add + RMSNorm carrying (hidden, residual) between layers,
QK-norm before RoPE, gated-SiLU MLP. Tensor parallelism when tp_size>1.

Attention is delegated to the FlashInferBackend via the scoped ForwardContext.
The model does not import FlashInfer, own wrappers, or call plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
from transformers import PretrainedConfig, Qwen3Config
from xllm_kernel.ops.normalization import rms_norm

from xllm.python import kernels
from xllm.python.layers import (
    Attention,
    ColumnParallelLinear,
    GatedMLP,
    HiddenParallelEmbedding,
    RMSNorm,
    RotaryEmbedding,
    RowParallelLinear,
)
from xllm.python.model_config import ModelRuntime, gqa_kwargs, model_args
from xllm.python.model_executor.cp_utils import cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    record_layer_event,
)  # noqa: F401
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
    gqa_head_split,
    load_causal_lm_weights,
    load_gqa_fused_attention,
)
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import PyModelBase


def qwen3_config(config: dict[str, Any]) -> PretrainedConfig:
    return Qwen3Config(
        **gqa_kwargs(
            Qwen3Config,
            config,
            hidden_size=1024,
            num_hidden_layers=28,
            num_attention_heads=16,
            intermediate_size=3072,
            max_position_embeddings=40960,
            tie_word_embeddings=True,
            causal=True,
        )
    )


class Qwen3Attention(nn.Module):
    qkv_proj: ColumnParallelLinear
    o_proj: RowParallelLinear
    q_norm: RMSNorm
    k_norm: RMSNorm

    def __init__(
        self,
        cfg: PretrainedConfig,
        runtime: ModelRuntime,
        layer_id: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        dtype = cfg.dtype
        self.layer_id = layer_id
        self.cfg = cfg
        num_heads, num_kv_heads = gqa_head_split(
            cfg.num_attention_heads, cfg.num_key_value_heads, runtime.parallel.tp_size
        )
        tp = runtime.parallel.tp_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_size = num_heads * self.head_dim
        self.kv_size = num_kv_heads * self.head_dim

        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size,
            self.q_size + 2 * self.kv_size,
            tp,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.o_proj = RowParallelLinear(
            self.q_size,
            cfg.hidden_size,
            tp,
            bias=cfg.attention_bias,
            dtype=dtype,
            device=device,
        )
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.attn = Attention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sliding_window=cfg.sliding_window or 0,
            causal=cfg.causal,
            layer_id=layer_id,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mrope_section: list[int] | None = None,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden)

        if mrope_section is not None and positions.dim() == 2:
            # mRoPE prefill: per-head Q/K RMSNorm (same math as the fused
            # kernel) then kernels.mrope, which does the time/height/width
            # section combination + rotation in one op.
            # cos_sin_cache here is the [max_pos, head_dim]=[cos_half|sin_half]
            # table; q/k stay 2D [N, num_heads*head_dim] as npu_mrope requires.
            num_tokens = qkv.size(0)
            q = rms_norm(
                qkv[:, : self.q_size].reshape(num_tokens * self.num_heads, self.head_dim),
                self.q_norm.weight,
                self.q_norm.eps,
            ).view(num_tokens, self.q_size)
            k = rms_norm(
                qkv[:, self.q_size : self.q_size + self.kv_size].reshape(num_tokens * self.num_kv_heads, self.head_dim),
                self.k_norm.weight,
                self.k_norm.eps,
            ).view(num_tokens, self.kv_size)
            v = qkv[:, self.q_size + self.kv_size :]
            q, k = kernels.mrope(
                positions,
                q,
                k,
                cos_sin_cache,
                self.head_dim,
                mrope_section=list(mrope_section),
                rotary_mode="half",
                cache_mode="interleave",
            )
        else:
            q, k, v = kernels.fused_qk_norm_rope(
                qkv,
                num_heads_q=self.num_heads,
                num_heads_k=self.num_kv_heads,
                eps=self.q_norm.eps,
                q_weight=self.q_norm.weight,
                k_weight=self.k_norm.weight,
                cos_sin_cache=cos_sin_cache,
                position_ids=positions,
            )

        attn_out = self.attn(q, k, v)
        return self.o_proj(attn_out)

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        load_gqa_fused_attention(self, weights, context, self.cfg.num_key_value_heads)
        self.o_proj.process_weights_after_loading()


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: PretrainedConfig,
        runtime: ModelRuntime,
        layer_id: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        dtype = cfg.dtype
        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.self_attn = Qwen3Attention(cfg, runtime, layer_id, device)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.mlp = GatedMLP(
            cfg.hidden_size,
            cfg.intermediate_size,
            runtime.parallel.tp_size,
            dtype,
            device,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        mrope_section: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)

        hidden = self.self_attn(positions, hidden, cos_sin_cache, cos, sin, mrope_section)

        hidden, residual = self.post_attention_layernorm(hidden, residual)
        hidden = self.mlp(hidden)
        return hidden, residual

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        weights.load_tensor(self.input_layernorm.weight, "input_layernorm.weight")
        weights.load_tensor(self.post_attention_layernorm.weight, "post_attention_layernorm.weight")
        self.self_attn.load_weights(weights.with_prefix("self_attn."), context)
        self.mlp.load_weights(weights.with_prefix("mlp."), context)
        self.mlp.process_weights_after_loading()


class Qwen3Model(nn.Module):
    embedding_rotation: torch.Tensor | None = None

    def __init__(
        self,
        cfg: PretrainedConfig,
        runtime: ModelRuntime,
        device: torch.device,
        *,
        create_embedding: bool = True,
        decoder_layer_type: type[Qwen3DecoderLayer] = Qwen3DecoderLayer,
    ) -> None:
        super().__init__()
        dtype = cfg.dtype
        tp = runtime.parallel.tp_size
        assert cfg.hidden_size % tp == 0
        self.embed_tokens: HiddenParallelEmbedding | None = None
        if create_embedding:
            self.embed_tokens = HiddenParallelEmbedding(
                cfg.vocab_size,
                cfg.hidden_size // tp,
                tp,
                dtype=dtype,
                device=device,
            )
        self.rotary = RotaryEmbedding(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_parameters["rope_theta"],
            dtype=dtype,
            device=device,
            rope_scaling={} if cfg.rope_parameters["rope_type"] == "default" else cfg.rope_parameters,
        )
        self.layers = cast(
            Sequence[Qwen3DecoderLayer],
            nn.ModuleList(decoder_layer_type(cfg, runtime, i, device) for i in range(cfg.num_hidden_layers)),
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.aux_hidden_capture = AuxHiddenCapture(runtime.layers_to_capture)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        mrope_section: list[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.embed_tokens is None:
            raise RuntimeError("input embedding has not been initialized")
        hidden = self.embed_tokens(input_ids)
        rotation = self.embedding_rotation
        if rotation is not None:
            hidden = (hidden.to(rotation.dtype) @ rotation.T).to(self.norm.weight.dtype)
        # The fused QK-norm+RoPE kernel requires int64 position ids, but C++
        # passes them as int32. Cast once here instead of once per layer. In the
        # captured decode graph this single cast is recorded inside the graph
        # (its output lives in the graph memory pool), so replay re-casts the
        # updated static_positions correctly.
        positions = positions.to(torch.int64).contiguous()
        # Context-Parallel: shard the sequence across the CP group after embed
        # and merge back before the final norm (model-side CP semantics). Only
        # active on prefill with cp_size>1; cp_context is None otherwise.
        cp_context = get_forward_context().cp_context
        if cp_context is not None:
            if self.aux_hidden_capture.enabled:
                raise NotImplementedError("aux hidden capture does not support context parallelism")
            hidden = cp_shard_rows(hidden, cp_context)
            positions = cp_shard_positions(positions, cp_context).contiguous()
        residual: torch.Tensor | None = None
        aux_hidden_buffer = self.aux_hidden_capture.create_buffer(hidden)
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(
                hidden,
                residual,
                positions,
                self.rotary.cos_sin_cache,
                None,
                None,
                mrope_section,
            )
            self.aux_hidden_capture.capture_layer(i, hidden, residual, aux_hidden_buffer)
            record_layer_event(i)
        hidden, _ = self.norm(hidden, residual)
        if cp_context is not None:
            hidden = cp_merge_rows(hidden, cp_context)
        return self.aux_hidden_capture.finalize(hidden, aux_hidden_buffer)


class Qwen3ForCausalLM(PyModelBase):
    """Top-level entry the C++ PyCausalLM drives."""

    model: Qwen3Model
    lm_head: ColumnParallelLinear | None

    def __init__(
        self, config: dict[str, Any] | PretrainedConfig, parallel_config: dict[str, Any], device: torch.device
    ) -> None:
        super().__init__()
        config = model_args(config)
        self.runtime = ModelRuntime.from_args(config, parallel_config)
        self.cfg = qwen3_config(config)

        parallel = self.runtime.parallel
        tp = parallel.tp_size
        dp = parallel.dp_size
        if tp * dp != int(parallel_config.get("world_size", tp * dp)):
            raise ValueError("world_size must equal tp_size * dp_size")
        if not 0 <= parallel.dp_rank < dp:
            raise ValueError("dp_rank must be in [0, dp_size)")
        self.model = Qwen3Model(self.cfg, self.runtime, device)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.lm_head = None
        if not config.get("embedding_mode", False):
            assert self.cfg.vocab_size % tp == 0
            self.lm_head = ColumnParallelLinear(  # pyright: ignore[reportIncompatibleVariableOverride]
                self.cfg.hidden_size,
                self.cfg.vocab_size // tp,
                tp,
                gather_output=True,
                dtype=self.cfg.dtype,
                device=device,
            )

    def pooler(self, hidden_states: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        """Pool the scheduler-selected final token rows, matching ATB Qwen3.

        Selection already accounts for sequence lengths and scheduler padding.
        Preserve a valid EOS row even when its token ID also denotes padding.
        """
        if selected_idxes is not None:
            hidden_states = hidden_states.index_select(0, selected_idxes)
        return torch.nn.functional.normalize(hidden_states, p=2, dim=1, eps=1e-12)

    # -- weight loading ---------------------------------------------------
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        all_weights = ScopedWeightLoader(state_dicts, src_prefixes=("model.", ""))
        ctx = self.runtime.parallel
        load_causal_lm_weights(
            self.model,
            None if self.lm_head is None else self.lm_head.weight,
            all_weights,
            ctx,
            tie_word_embeddings=self.cfg.tie_word_embeddings,
        )

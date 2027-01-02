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

"""DeepSeek-V4 multi-token prediction draft model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch
import torch.nn as nn

from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.layernorm import RMSNorm
from xllm.python.layers.linear import ColumnParallelLinear
from xllm.python.model_executor.forward_context import get_forward_context, record_layer_event
from xllm.python.model_loader import StateDictLike, W8A8WeightLoader
from xllm.python.models.base import PyModelBase
from xllm.python.models.deepseek_v4 import (
    DeepseekV4Config,
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    _build_rotary_tables,
    _DeepseekV4ForwardSetup,
    _find_checkpoint_key,
    _find_checkpoint_prefix,
    _hc_head_merge,
)


class DeepseekV4MtpLayer(DeepseekV4DecoderLayer):
    """One DeepSeek-V4 MTP fusion layer followed by a V4 decoder layer."""

    def __init__(
        self,
        cfg: DeepseekV4Config,
        layer_id: int,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__(cfg, layer_id, device)
        self.cfg = cfg
        self.enorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.hnorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.e_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)
        self.h_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=dtype, device=device)
        hc_dim = cfg.hc_mult * cfg.hidden_size
        self.hc_head_fn = nn.Parameter(torch.empty(cfg.hc_mult, hc_dim, dtype=torch.float32, device=device))
        self.hc_head_base = nn.Parameter(torch.empty(cfg.hc_mult, dtype=torch.float32, device=device))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32, device=device))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_size, hc_mult = self.cfg.hidden_size, self.cfg.hc_mult
        embedded = self.e_proj(self.enorm(inputs_embeds))
        if previous_hidden_states.size(-1) == hc_mult * hidden_size:
            previous = self.hnorm(previous_hidden_states.reshape(-1, hidden_size))
            projected = self.h_proj(previous).reshape(-1, hc_mult, hidden_size)
            hidden = embedded.unsqueeze(1) + projected
        else:
            fused = embedded + self.h_proj(self.hnorm(previous_hidden_states))
            hidden = fused.unsqueeze(1).repeat(1, hc_mult, 1)
        hidden = super().forward(hidden, input_ids)
        merged = _hc_head_merge(hidden, self.hc_head_fn, self.hc_head_base, self.hc_head_scale, self.cfg)
        return merged, hidden


class DeepseekV4MtpModel(_DeepseekV4ForwardSetup, nn.Module):
    """DeepSeek-V4 MTP body with checkpoint-owned or target-shared endpoints."""

    def __init__(self, cfg: DeepseekV4Config, device: torch.device) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.cfg = cfg
        tp = cfg.tp_size
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size // tp,
            tp,
            dtype=dtype,
            device=device,
        )
        self.layers = nn.ModuleList([DeepseekV4MtpLayer(cfg, layer_id, device) for layer_id in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.rotary, self.compress_rotary = _build_rotary_tables(cfg, device)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_size = self.cfg.hidden_size
        aux_width = self.cfg.hc_mult * hidden_size
        if input_embedding is None:
            metadata = get_forward_context().metadata
            requests = getattr(metadata, "num_actual_requests", None)
            if requests is None:
                requests = len(metadata.q_cu_seq_lens_host_values) - 1
            if requests > 0:
                message = "DeepSeek-V4 MTP requires input_embedding from the target or previous draft step"
                raise ValueError(message)
            input_embedding = self.norm.weight.new_zeros((input_ids.shape[0], aux_width), device=input_ids.device)
        elif input_embedding.size(-1) not in (hidden_size, aux_width):
            message = (
                f"DeepSeek-V4 MTP input hidden size must be {hidden_size} or {aux_width}, "
                f"but got {input_embedding.size(-1)}"
            )
            raise ValueError(message)

        hidden = self.embed_tokens(input_ids).masked_fill((positions == 0).unsqueeze(-1), 0)
        cp_ctx = self._prepare_dsa_forward(positions)

        if cp_ctx is not None:
            hidden = cp_ctx.shard_rows(hidden)
            input_embedding = cp_ctx.shard_rows(input_embedding)

        for layer_id, layer in enumerate(self.layers):
            hidden, aux_hidden = layer(hidden, input_embedding, input_ids)
            record_layer_event(layer_id)

        if cp_ctx is not None:
            hidden = cp_ctx.gather_restore(hidden)
            aux_hidden = cp_ctx.gather_restore(aux_hidden)
        hidden = self.norm(hidden, None)
        return hidden, aux_hidden.flatten(1)


class DeepseekV4MtpForCausalLM(DeepseekV4ForCausalLM):
    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        PyModelBase.__init__(self)
        target_cfg = DeepseekV4Config.from_dict(config, parallel_config)
        mtp_layers = max(int(config.get("num_nextn_predict_layers", 1)), 1)
        self.cfg = replace(
            target_cfg,
            model_type="deepseek_v4_mtp",
            n_layers=mtp_layers,
            n_hash_layers=0,
            compress_ratios=(target_cfg.compress_ratios + [1] * mtp_layers)[:mtp_layers],
        )
        self.model = DeepseekV4MtpModel(self.cfg, device)
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // self.cfg.tp_size,
            self.cfg.tp_size,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=device,
        )

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        loader = W8A8WeightLoader(
            self,
            state_dicts,
            self.cfg.tp_size,
            self.cfg.tp_rank,
            src_prefixes=("", "model."),
        )
        layer_prefixes: list[str] = []
        for layer_id in range(self.cfg.n_layers):
            checkpoint_prefix = _find_checkpoint_prefix(
                loader,
                (f"mtp.{layer_id}.", f"layers.{layer_id}."),
                ("e_proj.weight", "attn.wq_a.weight", "self_attn.wq_a.weight"),
            )
            if checkpoint_prefix is None:
                raise KeyError(f"DeepSeek-V4 MTP layer {layer_id} weights not found")
            layer_prefixes.append(checkpoint_prefix)

        first_prefix = layer_prefixes[0]
        embed_key = _find_checkpoint_key(
            loader,
            (
                first_prefix + "emb.tok_emb.weight",
                first_prefix + "embed.weight",
                first_prefix + "embed_tokens.weight",
            ),
        )
        norm = loader.get_tensor(first_prefix + "norm.weight")
        head_key = first_prefix + "head.weight"
        head = loader.get_tensor(head_key) if loader.has(head_key) else None
        embed = loader.get_tensor(embed_key) if embed_key is not None else None

        for layer_id, checkpoint_prefix in enumerate(layer_prefixes):
            parameter_prefix = f"model.layers.{layer_id}."
            weights = {
                name: loader.get_tensor(checkpoint_prefix + name)
                for name in (
                    "enorm.weight",
                    "hnorm.weight",
                    "e_proj.weight",
                    "h_proj.weight",
                    "hc_head_fn",
                    "hc_head_base",
                    "hc_head_scale",
                )
            }
            self._load_dsv4_decoder_layer(loader, checkpoint_prefix, layer_id)
            for name, tensor in weights.items():
                loader.copy_in(parameter_prefix + name, tensor)

        if embed is None:
            self.model.add_module("embed_tokens", None)
        else:
            loader.copy_in("model.embed_tokens.weight", loader.shard(embed, dim=1))
        loader.copy_in("model.norm.weight", norm)
        if head is None:
            self.add_module("lm_head", None)
        else:
            loader.copy_in("lm_head.weight", loader.shard(head, dim=0))

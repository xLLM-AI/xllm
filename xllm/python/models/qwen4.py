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

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from xllm.python.attention.backend import LayerCache
from xllm.python.layers import HiddenParallelEmbedding
from xllm.python.layers.npu.qwen3_5.gated_delta_net import NpuQwen3_5GatedDeltaNet
from xllm.python.layers.npu.qwen3_5.gdn_metadata_builder import (
    Qwen3_5GdnMetadataBuilder,
)
from xllm.python.layers.npu.qwen3_5.moe import NpuQwen3_5SparseMoEBlock
from xllm.python.layers.npu.qwen4.attention import Qwen4Attention
from xllm.python.layers.npu.qwen4.hyper_connection import HyperConnection
from xllm.python.layers.npu.qwen4.ple import PleBatch, PleHistory, Qwen4PLE
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding, RotaryInput
from xllm.python.model_executor.forward_context import record_layer_event
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
)
from xllm.python.models.qwen3_5 import Qwen3_5Config, QwenHybridForCausalLM
from xllm.python.models.qwen3_5_vl import QwenVisionMixin


@dataclass(kw_only=True)
class Qwen4Config(Qwen3_5Config):
    hc_count: int
    hc_lowrank: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    split_ngram_parts: int
    eos_token_id: int
    indexer_n_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    output_gate_type: str

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Qwen4Config:
        if d.get("num_speculative_tokens"):
            raise NotImplementedError("Qwen4 speculative decoding is unsupported")
        raw = d
        if d.get("model_path"):
            raw = json.loads((Path(d["model_path"]) / "config.json").read_text())
        text = raw.get("text_config", {})
        if raw.get("quantization_config") or text.get("quantization_config"):
            raise NotImplementedError("Qwen4 requires BF16 weights")
        text = {**text, **raw, **d}
        if text.get("indexer_kv_heads", 1) != 1:
            raise NotImplementedError("Qwen4 requires a single indexer KV head")
        base = Qwen3_5Config.from_dict(text, parallel_config)
        return cls(
            **vars(base),
            hc_count=text["hc_count"],
            hc_lowrank=text["hc_lowrank"],
            ple_layer_ids=tuple(text["ple_layer_ids"]),
            ple_embed_dim=text["ple_embed_dim"],
            ple_conv_kernel_size=text["ple_conv_kernel_size"],
            ngram_size=text["ngram_size"],
            heads_per_ngram=text["heads_per_ngram"],
            split_ngram_parts=text["split_ngram_parts"],
            eos_token_id=text.get("eos_token_id", 151645),
            indexer_n_heads=text["indexer_n_heads"],
            indexer_head_dim=text["indexer_head_dim"],
            indexer_budget=text["indexer_budget"],
            indexer_compress_ratio=text["indexer_compress_ratio"],
            output_gate_type=text["output_gate_type"],
        )

    def validate(self) -> None:
        super().validate()
        if self.dtype != torch.bfloat16 or self.output_gate_type != "sigmoid" or not self.attn_output_gate:
            raise NotImplementedError("Qwen4 requires BF16 and sigmoid output gates")
        if self.enable_flashcomm1 or self.dp_size != 1 or self.layers_to_capture:
            raise NotImplementedError("Qwen4 requires ordinary tensor-parallel decoding")
        if not all(self.is_moe_layer(i) for i in range(self.n_layers)):
            raise ValueError("Qwen4 requires routed experts in each layer")
        if set(self.layer_types) != {"linear_attention", "full_attention"}:
            raise ValueError("Qwen4 requires hybrid linear and full attention")
        if (
            self.indexer_n_heads <= 0
            or not 0 < int(self.head_dim * self.partial_rotary_factor) <= self.indexer_head_dim
        ):
            raise ValueError("QSA requires positive index heads wide enough for the rotary dimensions")
        if (
            self.indexer_compress_ratio <= 0
            or self.indexer_budget <= 0
            or self.indexer_budget % self.indexer_compress_ratio
        ):
            raise ValueError("QSA budget must contain whole compression groups")
        if self.hc_count <= 0 or self.ngram_size < 2 or self.ple_conv_kernel_size < 2 or self.heads_per_ngram < 1:
            raise ValueError("Invalid PLE n-gram geometry")
        if (
            self.ple_embed_dim <= 0
            or self.ple_embed_dim % ((self.ngram_size - 1) * self.heads_per_ngram)
            or self.split_ngram_parts <= 0
            or self.split_ngram_parts % self.tp_size
        ):
            raise ValueError("PLE embedding width and shards must divide evenly across heads and ranks")
        if any(i < 1 or i > self.n_layers or self.layer_types[i - 1] != "linear_attention" for i in self.ple_layer_ids):
            raise ValueError("PLE needs a one-based linear layer ID")


class Qwen4DecoderLayer(nn.Module):
    attention: NpuQwen3_5GatedDeltaNet | Qwen4Attention

    def __init__(self, cfg: Qwen4Config, layer_id: int, device: torch.device, rotary: PartialRotaryEmbedding) -> None:
        super().__init__()
        self.ple = Qwen4PLE(cfg, device) if layer_id + 1 in cfg.ple_layer_ids else None
        self.attn_mix = HyperConnection(cfg, device)
        self.mlp_mix = HyperConnection(cfg, device)
        if cfg.layer_types[layer_id] == "linear_attention":
            self.attention = NpuQwen3_5GatedDeltaNet(cfg, layer_id, device)
        else:
            self.attention = Qwen4Attention(cfg, layer_id, device, rotary)
        self.mlp = NpuQwen3_5SparseMoEBlock(cfg, device)

    def load_weights(self, state: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        if self.ple is not None:
            self.ple.load_weights(state.with_prefix("ple."))
        self.attn_mix.load_weights(state.with_prefix("attn_hyper_connection."))
        self.mlp_mix.load_weights(state.with_prefix("mlp_hyper_connection."))
        prefix = "self_attn." if isinstance(self.attention, Qwen4Attention) else "linear_attn."
        self.attention.load_weights(state.with_prefix(prefix), context)
        self.mlp.load_weights(state.with_prefix("mlp."), context)

    def forward(self, streams: torch.Tensor, ple: PleBatch | None, rotary: RotaryInput) -> torch.Tensor:
        if self.ple is not None and ple is not None:
            streams = self.ple(streams, ple)
        hidden, logits = self.attn_mix(streams)
        output = (
            self.attention(hidden, rotary) if isinstance(self.attention, Qwen4Attention) else self.attention(hidden)
        )
        streams = HyperConnection.inject(streams, output, logits)
        hidden, logits = self.mlp_mix(streams)
        return HyperConnection.inject(streams, self.mlp(hidden), logits)


class _Qwen4MetadataBuilder(Qwen3_5GdnMetadataBuilder):
    def __init__(self, cfg: Qwen4Config, layers: Sequence[Qwen4DecoderLayer]) -> None:
        super().__init__(cfg)
        self.layers = layers
        self.ple_history: PleHistory | None = None

    def bind_layer_caches(self, layer_caches: list[LayerCache]) -> None:
        super().bind_layer_caches(layer_caches)
        if self._shared_layout is not None:
            raise NotImplementedError("Qwen4 requires separate paged and recurrent caches")
        for layer, cache in zip(self.layers, layer_caches, strict=True):
            if layer.ple is not None:
                conv = cast("torch.Tensor", cache.conv)
                if self.ple_history is None or self.ple_history.token_cache.size(0) != conv.size(0):
                    self.ple_history = PleHistory(layer.ple.cfg, conv)
                layer.ple.bind_cache(self.ple_history)
            elif isinstance(layer.attention, Qwen4Attention):
                layer.attention.qsa.bind_cache(cache)


class Qwen4Model(nn.Module):
    capture_with_padding_slots = True

    def __init__(self, cfg: Qwen4Config, device: torch.device) -> None:
        super().__init__()
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // cfg.tp_size, cfg.tp_size, dtype=cfg.dtype, device=device
        )
        layers = nn.ModuleList()
        self.layers = cast("Sequence[Qwen4DecoderLayer]", layers)
        self._metadata_builder = _Qwen4MetadataBuilder(cfg, self.layers)
        self.execution_metadata_builders = (self._metadata_builder,)
        self.graph_max_kv_tokens = cfg.indexer_budget
        self.rotary = PartialRotaryEmbedding(cfg, device)
        layers.extend(Qwen4DecoderLayer(cfg, i, device, self.rotary) for i in range(cfg.n_layers))
        self.mixer = HyperConnection(cfg, device, final=True)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:
        rotary = self.rotary(positions)
        hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        streams = hidden.unsqueeze(1).expand(-1, self.mixer.count, -1)
        history = self._metadata_builder.ple_history
        ple = history.prepare(input_ids) if history is not None else None
        for i, layer in enumerate(self.layers):
            streams = layer(streams, ple, rotary)
            record_layer_event(i)
        return cast("torch.Tensor", self.mixer(streams)[0])


class Qwen4MoeForCausalLM(QwenHybridForCausalLM):
    config_cls: type[Qwen3_5Config] = Qwen4Config
    model_cls: type[nn.Module] = Qwen4Model

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        state = ScopedWeightLoader(state_dicts, src_prefixes=("model.language_model.", "model.", ""))
        model = cast("Qwen4Model", self.model)
        backbone = state.bind_source_root("embed_tokens.weight")
        context = ParallelLoadContext.from_config(self.cfg)
        head, name = (backbone, "embed_tokens.weight") if self.cfg.tie_word_embeddings else (state, "lm_head.weight")
        head.load_tensor(self.lm_head.weight, name, dim=0, rank=context.tp_rank, world_size=context.tp_size)
        backbone.load_tensor(
            model.embed_tokens.weight,
            "embed_tokens.weight",
            dim=1,
            rank=context.tp_rank,
            world_size=context.tp_size,
        )
        for i, layer in enumerate(model.layers):
            layer.load_weights(backbone.with_prefix(f"layers.{i}."), context)
        model.mixer.load_weights(backbone.with_prefix("hyper_connection_mixer."))


class Qwen4MoeForConditionalGeneration(QwenVisionMixin, Qwen4MoeForCausalLM):
    pass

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import xllm_kernel
from torch import nn
from typing_extensions import override

from xllm.python import distributed
from xllm.python.layers import (
    ColumnParallelLinear,
    HiddenParallelEmbedding,
    RMSNorm,
    RowParallelLinear,
)
from xllm.python.layers.attention import MLAAttention
from xllm.python.layers.moe_parallel import TokenParallelLayout
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    in_acl_graph,
    record_layer_event,
    wait_for_kv_layer,
)
from xllm.python.model_loader import ScopedWeightLoader, StateDictLike
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import MultimodalEmbeddings, PyModelBase
from xllm.python.models.deepseek_v32 import DeepseekV3Config, DeepseekV3Indexer
from xllm.python.models.kimi_k3_kda import KimiK3KDAAttention
from xllm.python.models.kimi_k3_moe import (
    KimiK3MLP,
    KimiK3MoE,
    build_projection,
    load_projection,
)
from xllm.python.models.kimi_k3_vit import KimiK3VisionConfig, KimiK3VisionModel
from xllm.python.platform import current_platform


@dataclass(frozen=True)
class ParallelConfig:
    tp_size: int = 1
    tp_rank: int = 0
    world_size: int = 1
    rank: int = 0
    ep_size: int = 1
    dp_size: int = 1
    kv_split_size: int = 1

    @classmethod
    def from_dict(cls, parallel_config: dict[str, Any]) -> ParallelConfig:
        if int(parallel_config.get("cp_size", 1)) != 1:
            raise NotImplementedError("Kimi K3 requires CP=1")
        tp_size = int(parallel_config.get("tp_size", 1))
        tp_rank = int(parallel_config.get("tp_rank", 0))
        return cls(
            tp_size=tp_size,
            tp_rank=tp_rank,
            world_size=int(parallel_config.get("world_size", tp_size)),
            rank=int(parallel_config.get("rank", tp_rank)),
            ep_size=int(parallel_config.get("ep_size", 1)),
            dp_size=int(parallel_config.get("dp_size", 1)),
            kv_split_size=int(parallel_config.get("kv_split_size", 1)),
        )

    def __post_init__(self) -> None:
        if not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("Kimi K3 TP rank and size are invalid")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("Kimi K3 global rank and size are invalid")
        if self.dp_size <= 0 or self.world_size % self.dp_size:
            raise ValueError("Kimi K3 requires DP size to divide world size")
        if self.ep_size != 1 and (
            self.world_size != self.dp_size * self.tp_size or self.ep_size not in (self.dp_size, self.world_size)
        ):
            raise ValueError("Kimi K3 requires EP=DP or global EP with world_size=DP*TP")

    @property
    def moe_tp_size(self) -> int:
        return self.tp_size if self.ep_size == 1 else self.world_size // self.ep_size


@dataclass
class KimiK3TextConfig:
    parallel: ParallelConfig
    dtype: torch.dtype
    enable_flashcomm1: bool
    causal = True
    sliding_window = 0
    hidden_size: int = 7168
    n_layers: int = 93
    layers_to_capture: tuple[int, ...] = ()
    n_heads: int = 96
    intermediate_size: int = 33792
    vocab_size: int = 163840
    rms_norm_eps: float = 1e-5
    hidden_act: str = "situ"
    tie_word_embeddings: bool = False
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    num_experts: int | None = 896
    num_experts_per_token: int | None = 16
    num_shared_experts: int = 2
    use_grouped_topk: bool = True
    num_expert_group: int = 1
    topk_group: int = 1
    moe_intermediate_size: int | None = 3072
    routed_expert_hidden_size: int | None = 3584
    moe_renormalize: bool = True
    moe_router_activation_func: str = "sigmoid"
    routed_scaling_factor: float = 1.0
    latent_moe_use_norm: bool = True
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float | None = 25.0
    attn_res_block_size: int = 12
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    logit_scale: float | None = None
    linear_attn_config: dict[str, Any] = field(default_factory=dict)
    dsa_config: dict[str, Any] = field(default_factory=dict)
    uses_quantized_weights: bool = False

    @property
    def index_topk(self) -> int:
        return int(self.dsa_config.get("index_topk", 2048))

    @classmethod
    def from_dict(cls, config: dict[str, Any], parallel_config: dict[str, Any]) -> KimiK3TextConfig:
        parallel = ParallelConfig.from_dict(parallel_config)
        dtype = PyModelBase.resolve_dtype(config)
        raw = config.get("text_config", config)
        if not isinstance(raw, dict):
            raise TypeError("Kimi K3 text_config must be a dictionary")

        def pick(*keys: str) -> Any:
            for source in (raw, config):
                for key in keys:
                    if key in source:
                        return source[key]
            return getattr(cls, keys[0])

        def optional_int(*keys: str) -> int | None:
            value = pick(*keys)
            return None if value is None else int(value)

        if not raw.get("mla_use_nope", config.get("mla_use_nope", True)) or raw.get(
            "mla_use_rope", config.get("mla_use_rope", False)
        ):
            raise ValueError("Kimi K3 requires NoPE MLA without RoPE")
        if not raw.get("mla_use_output_gate", config.get("mla_use_output_gate", True)):
            raise ValueError("Kimi K3 MLA requires output gating")
        quantized = (
            str(config.get("quantize_type", "")).lower() == "w4a8_dynamic"
            or str(config.get("quant_method", "")).lower() == "ascend_int4"
        )
        if quantized:
            if dtype != torch.bfloat16:
                raise ValueError("Kimi K3 W4A8 requires bfloat16 output")
            if config.get("quant_version") != "1.0.0":
                raise ValueError("Kimi K3 W4A8 weights require quant_version 1.0.0")
            if int(config.get("quant_group_size", 0)) != 0:
                raise ValueError("Kimi K3 currently supports per-channel W4A8 weights only")
        beta = pick("activation_situ_beta")
        linear_beta = pick("activation_situ_linear_beta")
        logit_scale = pick("logit_scale")
        return cls(
            parallel=parallel,
            dtype=dtype,
            enable_flashcomm1=parallel.tp_size > 1 and bool(config.get("enable_flashcomm1", True)),
            hidden_size=int(pick("hidden_size")),
            n_layers=int(pick("n_layers", "num_hidden_layers")),
            layers_to_capture=tuple(pick("layers_to_capture")),
            n_heads=int(pick("n_heads", "num_attention_heads")),
            intermediate_size=int(pick("intermediate_size")),
            vocab_size=int(pick("vocab_size")),
            rms_norm_eps=float(pick("rms_norm_eps")),
            hidden_act=str(pick("hidden_act")),
            tie_word_embeddings=bool(pick("tie_word_embeddings")),
            first_k_dense_replace=int(pick("first_k_dense_replace")),
            moe_layer_freq=int(pick("moe_layer_freq")),
            num_experts=optional_int("num_experts", "n_routed_experts"),
            num_experts_per_token=optional_int("num_experts_per_token", "num_experts_per_tok"),
            num_shared_experts=int(pick("num_shared_experts", "n_shared_experts")),
            use_grouped_topk=bool(pick("use_grouped_topk")),
            num_expert_group=int(pick("num_expert_group", "n_group")),
            topk_group=int(pick("topk_group")),
            moe_intermediate_size=optional_int("moe_intermediate_size"),
            routed_expert_hidden_size=optional_int("routed_expert_hidden_size"),
            moe_renormalize=bool(pick("moe_renormalize", "norm_topk_prob")),
            moe_router_activation_func=str(pick("moe_router_activation_func")),
            routed_scaling_factor=float(pick("routed_scaling_factor")),
            latent_moe_use_norm=bool(pick("latent_moe_use_norm")),
            activation_situ_beta=1.0 if beta is None else float(beta),
            activation_situ_linear_beta=None if linear_beta is None else float(linear_beta),
            attn_res_block_size=int(pick("attn_res_block_size")),
            q_lora_rank=int(pick("q_lora_rank")),
            kv_lora_rank=int(pick("kv_lora_rank")),
            qk_nope_head_dim=int(pick("qk_nope_head_dim")),
            qk_rope_head_dim=int(pick("qk_rope_head_dim")),
            v_head_dim=int(pick("v_head_dim")),
            logit_scale=None if logit_scale is None else float(logit_scale),
            linear_attn_config=dict(raw.get("linear_attn_config") or {}),
            dsa_config=dict(raw.get("dsa_config") or {}),
            uses_quantized_weights=quantized,
        )

    def __post_init__(self) -> None:
        parallel = self.parallel
        if len(set(self.layers_to_capture)) != len(self.layers_to_capture) or any(
            not 0 <= layer < self.n_layers for layer in self.layers_to_capture
        ):
            raise ValueError("Kimi K3 capture layers must be unique and within the decoder")
        for key in ("hidden_size", "vocab_size", "n_heads", "intermediate_size"):
            size = getattr(self, key)
            if size <= 0 or size % parallel.tp_size:
                raise ValueError(f"Kimi K3 {key} must be positive and divisible by tp_size")
        if self.n_layers <= 0:
            raise ValueError("Kimi K3 layer count must be positive")
        if self.rms_norm_eps <= 0:
            raise ValueError("Kimi K3 rms_norm_eps must be positive")
        if self.moe_layer_freq <= 0 or self.first_k_dense_replace < 0:
            raise ValueError("Kimi K3 MoE layer placement is invalid")
        if self.attn_res_block_size <= 0:
            raise ValueError("Kimi K3 attn_res_block_size must be positive")
        if self.hidden_act == "situ":
            if self.activation_situ_beta <= 0:
                raise ValueError("SiTU beta must be positive")
            if self.activation_situ_linear_beta is not None and self.activation_situ_linear_beta <= 0:
                raise ValueError("SiTU linear_beta must be positive when enabled")
        elif self.hidden_act != "silu":
            raise ValueError(f"Unsupported Kimi K3 activation: {self.hidden_act}")
        if self.moe_router_activation_func not in ("sigmoid", "softmax"):
            raise ValueError("Kimi K3 router activation must be sigmoid or softmax")
        quantized = self.uses_quantized_weights
        if quantized:
            if self.num_experts is None:
                raise ValueError("Kimi K3 W4A8 requires routed experts")
            if 16 % parallel.moe_tp_size:
                raise ValueError("Kimi K3 W4A8 scale_bias requires moe_tp_size to divide 16")
        if self.num_experts is not None:
            if self.num_experts_per_token is None or self.moe_intermediate_size is None:
                raise ValueError("Kimi K3 MoE dimensions are incomplete")
            if self.routed_expert_hidden_size is None or self.routed_expert_hidden_size <= 0:
                raise ValueError("Kimi K3 routed_expert_hidden_size must be positive")
            alignment = 64 * parallel.moe_tp_size if quantized else parallel.tp_size
            if self.moe_intermediate_size <= 0 or self.moe_intermediate_size % alignment:
                raise ValueError(f"Kimi K3 MoE intermediate_size must be positive and divisible by {alignment}")
            if quantized and self.hidden_act == "situ" and self.moe_intermediate_size > 4096 * parallel.moe_tp_size:
                raise ValueError("Kimi K3 SiTU quantization supports at most 4096 channels per expert shard")
            if self.num_shared_experts < 0:
                raise ValueError("Kimi K3 num_shared_experts must be non-negative")
            if quantized and self.moe_intermediate_size * self.num_shared_experts % parallel.tp_size:
                raise ValueError("Kimi K3 shared intermediate size must be divisible by tp_size")
            if quantized and self.routed_expert_hidden_size % 8:
                raise ValueError("Kimi K3 W4A8 routed hidden size must be divisible by 8")
            if not 0 < self.num_experts_per_token <= self.num_experts:
                raise ValueError("Kimi K3 num_experts_per_token must be within num_experts")
            if self.num_experts % parallel.ep_size:
                raise ValueError("Kimi K3 experts must divide evenly across EP ranks")
            if self.use_grouped_topk:
                if not 0 < self.topk_group <= self.num_expert_group:
                    raise ValueError("Kimi K3 topk_group must be within expert groups")
                if self.num_experts % self.num_expert_group:
                    raise ValueError("Kimi K3 experts must divide evenly into expert groups")
                if self.num_experts_per_token > self.topk_group * (self.num_experts // self.num_expert_group):
                    raise ValueError("Kimi K3 selected groups cannot supply enough experts per token")
        if self.logit_scale is not None and self.logit_scale <= 0:
            raise ValueError("Kimi K3 logit_scale must be positive")
        if min(self.q_lora_rank, self.kv_lora_rank, self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim) <= 0:
            raise ValueError("Kimi K3 MLA dimensions must be positive")
        linear = self.linear_attn_config
        kda_layers = tuple(int(layer) for layer in linear.get("kda_layers", ()))
        full_attn_layers = tuple(int(layer) for layer in linear.get("full_attn_layers", ()))
        layer_numbers = kda_layers + full_attn_layers
        if len(set(layer_numbers)) != len(layer_numbers):
            raise ValueError("Kimi K3 attention layer lists must not overlap or repeat")
        if any(layer < 1 or layer > self.n_layers for layer in layer_numbers):
            raise ValueError("Kimi K3 attention layer numbers must be within [1, n_layers]")
        if full_attn_layers and len(layer_numbers) != self.n_layers:
            raise ValueError("Kimi K3 kda_layers and full_attn_layers must cover all layers")
        linear["kda_layers"] = frozenset(kda_layers)
        if kda_layers:
            heads = int(linear["num_heads"])
            if heads <= 0 or heads % parallel.tp_size or int(linear["head_dim"]) <= 0:
                raise ValueError("Kimi KDA requires positive dimensions and heads divisible by TP size")
            if not linear.get("use_full_rank_gate", False):
                raise ValueError("Kimi KDA requires a full-rank gate")
            if not 2 <= int(linear["short_conv_kernel_size"]) <= 6:
                raise ValueError("Kimi KDA convolution requires two to six taps")
            if linear.get("gate_lower_bound") is None:
                linear["gate_lower_bound"] = -5.0
            elif not -5.0 <= linear["gate_lower_bound"] < 0:
                raise ValueError("Kimi KDA gate lower bound must be in [-5, 0)")
        if dsa := self.dsa_config:
            layers = frozenset(dsa["dsa_layers"])
            if not layers or not layers <= set(range(1, self.n_layers + 1)).difference(kda_layers):
                raise ValueError("Kimi DSA layers must be MLA layers")
            dsa["dsa_layers"] = layers
            if dsa.get("index_rope_dim", 0) or dsa.get("index_k_norm_type", "layernorm") != "layernorm":
                raise ValueError("Kimi DSA requires a non-rotary LayerNorm indexer")
            if dsa.get("index_topk_freq", 1) != 1:
                raise ValueError("Kimi DSA requires per-layer top-k selection")
            if min(dsa["index_num_heads"], dsa["index_head_dim"], dsa["index_topk"]) <= 0:
                raise ValueError("Kimi DSA index dimensions must be positive")
        if parallel.kv_split_size > 1 and len(kda_layers) + len(self.dsa_config.get("dsa_layers", ())) < self.n_layers:
            raise NotImplementedError("Kimi K3 dense MLA requires kv_split_size=1")


class KimiK3MLAAttention(MLAAttention):
    W_UK: torch.Tensor
    W_UV: torch.Tensor

    def __init__(
        self,
        config: KimiK3TextConfig,
        layer_id: int,
        device: torch.device,
    ) -> None:
        parallel, dtype = config.parallel, config.dtype
        heads = config.n_heads // parallel.tp_size
        super().__init__(config, heads, layer_id)
        self.cfg = config
        self.indexer = None
        dsa = config.dsa_config
        self.mixed_mla = bool(dsa) and (
            len(dsa["dsa_layers"]) + len(config.linear_attn_config["kda_layers"]) < config.n_layers
        )
        if dsa and layer_id + 1 in dsa["dsa_layers"]:
            self.indexer = DeepseekV3Indexer(
                DeepseekV3Config(
                    hidden_size=config.hidden_size,
                    q_lora_rank=config.q_lora_rank,
                    qk_rope_head_dim=0,
                    index_n_heads=dsa["index_num_heads"],
                    index_head_dim=dsa["index_head_dim"],
                    index_topk=config.index_topk,
                    dtype=dtype,
                ),
                device,
            )
        q_rank = config.q_lora_rank
        self.q_a_layernorm = RMSNorm(q_rank, config.rms_norm_eps, dtype=dtype, device=device)
        self.kv_a_layernorm = RMSNorm(config.kv_lora_rank, config.rms_norm_eps, dtype=dtype, device=device)
        qkv_size = q_rank + config.kv_lora_rank + config.qk_rope_head_dim
        self.qkv_a_proj = build_projection(config, qkv_size, device, replicated=True)
        self.q_b_proj = build_projection(
            config,
            heads * (config.qk_nope_head_dim + config.qk_rope_head_dim),
            device,
            in_features=q_rank,
        )
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            heads * (config.qk_nope_head_dim + config.v_head_dim),
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.g_proj = nn.Linear(config.hidden_size, heads * config.v_head_dim, bias=False, dtype=dtype, device=device)
        self.o_proj = RowParallelLinear(
            heads * config.v_head_dim,
            config.hidden_size,
            parallel.tp_size,
            dtype=dtype,
            device=device,
            reduce_results=False,
        )
        self.register_buffer(
            "W_UK",
            torch.empty(heads, config.qk_nope_head_dim, config.kv_lora_rank, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "W_UV",
            torch.empty(heads, config.kv_lora_rank, config.v_head_dim, dtype=dtype, device=device),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        token_count = hidden_states.shape[0]
        q_lora, latent, k_pe = self.qkv_a_proj(hidden_states).split(
            [cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_rope_head_dim], -1
        )
        q_lora = self.q_a_layernorm(q_lora)
        query = self.q_b_proj(q_lora).view(token_count, self.num_heads, -1)
        k_latent = self.kv_a_layernorm(latent)
        k_pe = k_pe.unsqueeze(1)
        context = get_forward_context()
        backend = context.attention_backend
        metadata = context.metadata
        if (
            self.indexer is None
            and not in_acl_graph()
            and metadata.kv_seq_lens_host_values
            and sum(metadata.kv_seq_lens_host_values) == token_count
        ):
            kv = self.kv_b_proj(k_latent).view(token_count, self.num_heads, -1)
            k_nope, value = kv.split([cfg.qk_nope_head_dim, cfg.v_head_dim], dim=-1)
            values = backend.execute_mla_prefill(query, k_nope, value, k_latent.unsqueeze(1), k_pe, self)
        else:
            q_nope, q_pe = query.split([cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], -1)
            q_latent = torch.bmm(q_nope.transpose(0, 1), self.W_UK).transpose(0, 1)
            topk = None
            if self.indexer is not None:
                topk = self.indexer.select_qli(hidden_states, q_lora, backend.mla_index_context(self))
            output = backend.execute_mla(q_latent, q_pe, k_latent.unsqueeze(1), k_pe, self, topk=topk)
            values = torch.bmm(output.transpose(0, 1), self.W_UV).transpose(0, 1)
        gated = values.reshape(token_count, -1) * self.g_proj(hidden_states).sigmoid()
        return self.o_proj(gated)

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        if self.indexer is None and weights.has("indexer.wq_b.weight"):
            raise ValueError("Checkpoint indexer weights require a matching DSA layer")
        cfg = self.cfg
        load_projection(self.qkv_a_proj, weights, ("q_a_proj", "kv_a_proj_with_mqa"))
        load_projection(self.q_b_proj, weights, "q_b_proj", cfg.parallel)
        for name, module, dim in (
            ("kv_b_proj", self.kv_b_proj, 0),
            ("g_proj", self.g_proj, 0),
            ("o_proj", self.o_proj, 1),
        ):
            key = f"{name}.weight"
            weight = weights.get_tensor(key)
            shard = (key, dim, cfg.parallel.tp_rank, cfg.parallel.tp_size)
            tensor = weights.shard_value(weight, *shard)
            if not tensor.is_floating_point():
                scale, offset = (weights.get_tensor(f"{key}_{suffix}").float() for suffix in ("scale", "offset"))
                if scale.ndim == 1:
                    scale, offset = scale.unsqueeze(-1), offset.unsqueeze(-1)
                if cfg.parallel.tp_size > 1:
                    scale, offset = (weights.shard_value(v.expand_as(weight), *shard) for v in (scale, offset))
                tensor = (tensor.float() - offset) * scale
            weights.copy(module.weight, tensor, key)
        for name in ("q_a_layernorm", "kv_a_layernorm"):
            weights.load_tensor(getattr(self, name).weight, f"{name}.weight")
        if self.indexer is not None:
            for name in ("wq_b.weight", "k_norm.weight", "k_norm.bias"):
                weights.load_tensor(self.indexer.get_parameter(name), "indexer." + name)
            sources = ("indexer.wk.weight", "indexer.weights_proj.weight")
            weights.load_fused(self.indexer.wk_weights_proj.weight, sources, "indexer.wk_weights_proj.weight", 0, 1)
        weight = self.kv_b_proj.weight.detach().view(
            self.num_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank
        )
        uk, uv = weight.split([cfg.qk_nope_head_dim, cfg.v_head_dim], 1)
        self.W_UK.copy_(uk)
        self.W_UV.copy_(uv.transpose(1, 2))
        self.o_proj.process_weights_after_loading()


def _apply_attention_residual(
    values: torch.Tensor,
    projection: nn.Linear,
    norm: RMSNorm,
) -> torch.Tensor:
    values_float = values.float()
    normed = xllm_kernel.rms_norm(values_float, norm.weight.float(), norm.eps)
    scores = F.linear(normed, projection.weight.float()).squeeze(-1)
    probabilities = torch.softmax(scores, dim=-1).unsqueeze(1)
    return torch.matmul(probabilities, values_float).squeeze(1).to(values.dtype)


class KimiK3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiK3TextConfig,
        layer_id: int,
        device: torch.device,
        capture: AuxHiddenCapture | None,
    ) -> None:
        super().__init__()
        dtype = config.dtype
        self.capture = capture
        self.layer_id = layer_id
        self.tp_size = config.parallel.tp_size
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        attention = (
            KimiK3KDAAttention if layer_id + 1 in config.linear_attn_config["kda_layers"] else KimiK3MLAAttention
        )
        self.self_attn = attention(config, layer_id, device)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        if (
            config.num_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        ):
            self.mlp: KimiK3MLP | KimiK3MoE = KimiK3MoE(config, device)
        else:
            self.mlp = KimiK3MLP(config, device)
        self.starts_block = layer_id % config.attn_res_block_size == 0
        if layer_id:
            self.self_attention_res_norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
            self.self_attention_res_proj = nn.Linear(config.hidden_size, 1, bias=False, dtype=dtype, device=device)
        self.mlp_res_norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.mlp_res_proj = nn.Linear(config.hidden_size, 1, bias=False, dtype=dtype, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        layout: TokenParallelLayout | None,
        block_residual: torch.Tensor,
        buffer: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wait_for_kv_layer(self.layer_id)
        prefix_sum = hidden_states
        if self.layer_id:
            values = torch.cat((block_residual, prefix_sum.unsqueeze(1)), dim=1)
            hidden_states = _apply_attention_residual(
                values,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
            )
            if self.starts_block:
                block_residual = values
            del values
        if self.capture is not None:
            if layout is not None:
                hidden_states = layout.gather(hidden_states)
            self.capture.capture_layer(self.layer_id - 1, hidden_states, None, buffer)
        hidden_states = self.input_layernorm(hidden_states)
        if layout is not None and self.capture is None:
            hidden_states = layout.gather(hidden_states)
        attention_output = self.self_attn(hidden_states)
        if layout is not None:
            attention_output = layout.reduce_scatter(attention_output)
        elif self.tp_size > 1:
            distributed.all_reduce_(attention_output)
        prefix_sum = attention_output if self.starts_block else prefix_sum + attention_output
        hidden_states = _apply_attention_residual(
            torch.cat((block_residual, prefix_sum.unsqueeze(1)), dim=1),
            self.mlp_res_proj,
            self.mlp_res_norm,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, layout)
        output = prefix_sum + hidden_states
        record_layer_event(self.layer_id)
        return output, block_residual

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        names: tuple[str, ...] = ("input_layernorm", "post_attention_layernorm", "mlp_res_norm", "mlp_res_proj")
        if self.layer_id:
            names += ("self_attention_res_norm", "self_attention_res_proj")
        for name in names:
            weights.load_tensor(getattr(self, name).weight, f"{name}.weight")
        self.self_attn.load_weights(weights.with_prefix("self_attn."))
        prefix = "mlp." if isinstance(self.mlp, KimiK3MLP) else "block_sparse_moe."
        self.mlp.load_weights(weights.with_prefix(prefix))


class KimiK3TextModel(nn.Module):
    def __init__(
        self,
        config: KimiK3TextConfig,
        device: torch.device,
    ) -> None:
        super().__init__()
        parallel, dtype = config.parallel, config.dtype
        self.enable_flashcomm1 = config.enable_flashcomm1

        self.embed_tokens = HiddenParallelEmbedding(
            config.vocab_size,
            config.hidden_size // parallel.tp_size,
            parallel.tp_size,
            dtype=dtype,
            device=device,
        )
        layers_to_capture = config.layers_to_capture
        self.aux_hidden_capture = AuxHiddenCapture(layers_to_capture)
        self.layers = nn.ModuleList(
            KimiK3DecoderLayer(
                config,
                i,
                device,
                self.aux_hidden_capture if i - 1 in layers_to_capture else None,
            )
            for i in range(config.n_layers)
        )
        self.output_attn_res_norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.output_attn_res_proj = nn.Linear(config.hidden_size, 1, bias=False, dtype=dtype, device=device)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.tp_size = parallel.tp_size
        self.tp_rank = parallel.tp_rank

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        if hidden_states.shape[1:] != self.norm.weight.shape:
            raise ValueError("Kimi K3 input must have shape [tokens, hidden_size]")
        capture = self.aux_hidden_capture
        buffer = capture.create_buffer(hidden_states)

        layout = None
        if self.enable_flashcomm1 and not in_acl_graph():
            metadata = get_forward_context().metadata
            if metadata.has_initial_state is not None or hidden_states.shape[0] > metadata.q_cu_seq_lens.numel() - 1:
                layout = TokenParallelLayout(hidden_states.shape[0], self.tp_size, self.tp_rank)
                hidden_states = layout.shard(hidden_states)
        block_residual = hidden_states.unsqueeze(1)
        for layer in self.layers:
            hidden_states, block_residual = layer(hidden_states, layout, block_residual, buffer)
        hidden_states = _apply_attention_residual(
            torch.cat((block_residual, hidden_states.unsqueeze(1)), dim=1),
            self.output_attn_res_proj,
            self.output_attn_res_norm,
        )
        if layout is not None:
            hidden_states = layout.gather(hidden_states)
        capture.capture_layer(len(self.layers) - 1, hidden_states, None, buffer)
        return capture.finalize(self.norm(hidden_states), buffer)

    def load_weights(self, weights: ScopedWeightLoader) -> None:
        for name, module, dim in (
            ("embed_tokens", self.embed_tokens, 1),
            ("output_attn_res_norm", self.output_attn_res_norm, None),
            ("output_attn_res_proj", self.output_attn_res_proj, None),
            ("norm", self.norm, None),
        ):
            weights.load_tensor(module.weight, f"{name}.weight", dim=dim, rank=self.tp_rank, world_size=self.tp_size)
        for layer_id, layer in enumerate(self.layers):
            layer.load_weights(weights.with_prefix(f"layers.{layer_id}."))


class KimiK3ForConditionalGeneration(PyModelBase):
    accepts_visual_masks = True

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        if (model_path := config.get("model_path")) is not None:
            with (Path(model_path) / "config.json").open() as source:
                config = json.load(source) | config
        self.cfg = KimiK3TextConfig.from_dict(config, parallel_config)
        if (
            device.type in ("npu", "privateuseone")
            and self.cfg.linear_attn_config["kda_layers"]
            and self.cfg.dtype != torch.bfloat16
        ):
            raise ValueError("Kimi KDA convolution on NPU requires bfloat16")
        if self.cfg.uses_quantized_weights and (
            device.type not in ("npu", "privateuseone")
            or current_platform.get_ascend_soc_generation(resolve_ambiguous=True) != "a3"
        ):
            raise ValueError("Kimi K3 W4A8 requires Ascend A3 (ascend910_93) for SiTU quantization")
        vision = KimiK3VisionConfig.from_dict(config, self.cfg.hidden_size)
        self.model: KimiK3TextModel = KimiK3TextModel(self.cfg, device)
        parallel, dtype = self.cfg.parallel, self.cfg.dtype
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // parallel.tp_size,
            parallel.tp_size,
            gather_output=True,
            dtype=dtype,
            device=device,
        )
        self.vision_model = KimiK3VisionModel(vision, parallel, dtype, device)

    @override
    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        logits = super().compute_logits(hidden, selected_idxes)
        return logits if self.cfg.logit_scale is None else logits * self.cfg.logit_scale

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        weights = ScopedWeightLoader(
            state_dicts,
            src_prefixes=("", "model."),
            name_aliases={
                "mm_projector.linear_1.weight": ("mm_projector.linear_1.weight", "mm_projector.proj.0.weight"),
                "mm_projector.linear_2.weight": ("mm_projector.linear_2.weight", "mm_projector.proj.2.weight"),
            },
        )
        backbone = weights.with_source_prefixes("language_model.model.", "model.", "").bind_source_root(
            "embed_tokens.weight"
        )
        self.vision_model.load_weights(weights)
        self.model.load_weights(backbone)
        if self.cfg.tie_word_embeddings:
            head, name = backbone, "embed_tokens.weight"
        else:
            head = weights.with_source_prefixes("language_model.lm_head.", "lm_head.", "model.lm_head.", "head.")
            name = "weight"
        parallel = self.cfg.parallel
        head.load_tensor(self.lm_head.weight, name, dim=0, rank=parallel.tp_rank, world_size=parallel.tp_size)

    @property
    def encode(self) -> KimiK3VisionModel:
        return self.vision_model

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
        *,
        image_mask: torch.Tensor | None = None,
        video_mask: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        visual: list[tuple[torch.Tensor, torch.Tensor]] = []
        for embeddings, mask in ((image_embeds, image_mask), (video_embeds, video_mask)):
            if embeddings is None:
                continue
            if mask is None or mask.dtype != torch.bool or mask.numel() != input_ids.shape[0]:
                raise ValueError("Expected one scheduled visual mask entry per token")
            if embeddings.ndim != 2 or embeddings.shape[1] != self.cfg.hidden_size:
                raise ValueError("Invalid visual embedding width")
            visual.append((embeddings, mask))
        hidden = self.model.embed_tokens(input_ids)
        for embeddings, mask in visual:
            hidden.masked_scatter_(mask.reshape(-1, 1), embeddings.to(hidden))
        return MultimodalEmbeddings(hidden)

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
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Sequence, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python import distributed as _distributed
from xllm.python import kernels
from xllm.python.layers.attention import Attention
from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.layernorm import RMSNorm
from xllm.python.layers.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.moe_parallel import dp_gather_tokens
from xllm.python.layers.rotary_embedding import RotaryEmbedding
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    record_layer_event,
)
from xllm.python.model_loader import StateDictLike, W8A8WeightLoader
from xllm.python.model_loader.module_loaders import load_w8a8_dynamic_projection
from xllm.python.models.base import PyModelBase
from xllm.python.models.base import pick_config_value as _pick
from xllm.python.models.deepseek_v4 import (
    DeepseekV4Config,
    DeepseekV4ForCausalLM,
    DeepseekV4MoE,
    DeepseekV4RotaryEmbedding,
    _DeepseekHyperConnection,
    _find_checkpoint_key,
    _require_checkpoint_key,
)
from xllm.python.models.deepseek_v32 import DeepseekV3MLP, W8A8DynamicLinear
from xllm.python.models.deepseek_v41_engram import (
    _E4M3_SUBNORMAL_STEP,
    ENGRAM_STORAGE_FP8,
    ENGRAM_STORAGE_INT8,
    Engram,
    EngramHashState,
    EngramLayout,
    _e4m3_to_float,
    _validate_ue8m0_scale_bytes,
    image_sentinel_mask,
    load_quarot_gate_unrotate,
    ue8m0_to_scale,
)

if TYPE_CHECKING:
    from xllm.python.attention.csa2_attention import Csa2AttentionBackend, Csa2LayerContext
    from xllm.python.attention.dsa_metadata import DsaMetadata


CSA2_MODE_SWA = "swa"
CSA2_MODE_FULL = "full"
CSA2_MODE_REINDEX = "reindex"
CSA2_MODE_REUSE = "reuse"


@dataclass(frozen=True)
class CSA2LayerMode:
    mode: str
    # 0: SWA only; 1: decoder main KV; 2: pooled encoder main KV.
    compress_ratio: int

    @property
    def is_csa2(self) -> bool:
        return self.mode != CSA2_MODE_SWA

    @property
    def is_full(self) -> bool:
        return self.mode == CSA2_MODE_FULL

    @property
    def is_reindex(self) -> bool:
        return self.mode == CSA2_MODE_REINDEX

    @property
    def is_reuse(self) -> bool:
        return self.mode == CSA2_MODE_REUSE


def _build_csa2_layer_modes(cfg: DeepseekV41Config) -> list[CSA2LayerMode]:
    index_source_set = set(cfg.index_source_layer_ids)
    kv_sources = sorted(set(cfg.kv_source_layer_ids))
    index_sources = sorted(index_source_set)
    n_layers = cfg.n_layers
    for kind, sources in (("kv", kv_sources), ("index", index_sources)):
        for source in sources:
            if not 0 <= source < n_layers:
                raise ValueError(f"{kind} source layer {source} is outside the model's {n_layers} layers")
    non_indexed = [source for source in kv_sources if source not in index_source_set]
    if non_indexed:
        raise ValueError(f"kv source layers must also be index sources: {non_indexed}")
    first_kv_source = kv_sources[0] if kv_sources else n_layers
    if index_sources and index_sources[0] < first_kv_source:
        raise ValueError(f"index source layer {index_sources[0]} has no preceding kv source layer")
    ratios = cfg.compress_ratios
    for source in kv_sources:
        if source >= len(ratios) or ratios[source] <= 0:
            raise ValueError(f"kv source layer {source} must have a positive compress ratio")

    source_modes = dict.fromkeys(index_sources, CSA2_MODE_REINDEX)
    source_modes.update(dict.fromkeys(kv_sources, CSA2_MODE_FULL))
    modes: list[CSA2LayerMode] = []
    for layer_id in range(n_layers):
        ratio = ratios[layer_id] if layer_id < len(ratios) else 0
        mode = (
            CSA2_MODE_SWA if ratio <= 0 or layer_id < first_kv_source else source_modes.get(layer_id, CSA2_MODE_REUSE)
        )
        modes.append(CSA2LayerMode(mode=mode, compress_ratio=max(ratio, 0)))
    return modes


def _int_list(d: dict[str, Any], key: str) -> list[int]:
    return [int(item) for item in _pick(d, key, default=[])]


def _parse_v41_compress_ratios(raw: Sequence[int], n_layers: int) -> list[int]:
    ratios = [int(ratio) for ratio in raw]
    for ratio in ratios:
        if ratio not in (0, 1, 2, 4):
            raise ValueError(f"unsupported DeepSeek-V4.1 compression ratio: {ratio}")
    if len(ratios) < n_layers:
        ratios.extend([0] * (n_layers - len(ratios)))
    return ratios[:n_layers]


@dataclass
class DeepseekV41Config(DeepseekV4Config):
    model_type: str = "deepseek_v41"
    hidden_size: int = 5120
    n_layers: int = 40
    q_lora_rank: int = 1280
    rms_norm_eps: float = 1e-20
    n_routed_experts: int = 384
    moe_intermediate_size: int = 2304
    dense_ffn_intermediate_size: int = 0
    index_n_heads: int = 32
    kv_source_layer_ids: list[int] = field(default_factory=list)
    index_source_layer_ids: list[int] = field(default_factory=list)
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    engram_layer_ids: list[int] = field(default_factory=list)
    engram_num_embeddings: list[int] = field(default_factory=list)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_compressed_vocab_size: int = 99092
    engram_pad_token_id: int = -1
    image_token_id: int = -1
    model_path: str = ""

    @property
    def intermediate_size(self) -> int:
        if self.dense_ffn_intermediate_size > 0:
            return self.dense_ffn_intermediate_size
        if self.moe_intermediate_size > 0:
            return self.moe_intermediate_size
        return max(self.hidden_size * 4, 0)

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> DeepseekV41Config:
        cfg = super().from_dict(d, parallel_config)
        return replace(
            cfg,
            model_path=str(d.get("model_path") or ""),
            dense_ffn_intermediate_size=int(_pick(d, "intermediate_size", default=cfg.dense_ffn_intermediate_size)),
            # Re-parse: V4's from_dict normalized "ratio <= 1 -> 1".
            compress_ratios=_parse_v41_compress_ratios(list(d.get("compress_ratios") or []), cfg.n_layers),
            # V4.1 removed hash routing (gate.tid2eid); the field stays for
            # the inherited V4 machinery.
            n_hash_layers=0,
            kv_source_layer_ids=_int_list(d, "kv_source_layer_ids"),
            index_source_layer_ids=_int_list(d, "index_source_layer_ids"),
            candidate_source_layer_id=int(_pick(d, "candidate_source_layer_id", default=cfg.candidate_source_layer_id)),
            candidate_topk_blocks=int(_pick(d, "candidate_topk_blocks", default=cfg.candidate_topk_blocks)),
            candidate_block_size=int(_pick(d, "candidate_block_size", default=cfg.candidate_block_size)),
            engram_layer_ids=_int_list(d, "engram_layer_ids"),
            engram_num_embeddings=_int_list(d, "engram_num_embeddings"),
            engram_max_ngram_size=int(_pick(d, "engram_max_ngram_size", default=cfg.engram_max_ngram_size)),
            engram_vocab_size=int(_pick(d, "engram_vocab_size", default=cfg.engram_vocab_size)),
            engram_n_heads=int(_pick(d, "engram_n_heads", default=cfg.engram_n_heads)),
            engram_head_dim=int(_pick(d, "engram_head_dim", default=cfg.engram_head_dim)),
            engram_compressed_vocab_size=int(
                _pick(d, "engram_compressed_vocab_size", default=cfg.engram_compressed_vocab_size)
            ),
            engram_pad_token_id=int(_pick(d, "engram_pad_token_id", default=cfg.engram_pad_token_id)),
            image_token_id=int(_pick(d, "image_token_id", default=cfg.image_token_id)),
        )


V41_QUANT_FP8 = "fp8"
V41_QUANT_ASCEND = "ascend"
V41_QUANT_NONE = "none"


def _detect_v41_quant_mode(model_path: str) -> str:
    if not model_path:
        logger.warning("DeepSeek-V4.1 quant mode detection: model_path missing; defaulting to bf16 (V41_QUANT_NONE)")
        return V41_QUANT_NONE
    if os.path.isfile(os.path.join(model_path, "quant_model_description.json")):
        return V41_QUANT_ASCEND
    config_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(config_path):
        return V41_QUANT_NONE
    with open(config_path, encoding="utf-8") as handle:
        checkpoint_config = json.load(handle)
    quant_config = checkpoint_config.get("quantization_config") or {}
    method = quant_config.get("quant_method")
    if method == "fp8":
        return V41_QUANT_FP8
    if method == "ascend":
        return V41_QUANT_ASCEND
    return V41_QUANT_NONE


def _make_v41_linear(
    in_features: int,
    out_features: int,
    quant_mode: str,
    dtype: torch.dtype,
    device: torch.device,
) -> nn.Module:
    if quant_mode == V41_QUANT_ASCEND:
        return W8A8DynamicLinear(
            in_features,
            out_features,
            device,
            transpose_weight_after_loading=False,
        )
    return nn.Linear(in_features, out_features, bias=False, dtype=dtype, device=device)


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = mixes[:, 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult))
    comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult))
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    return pre, post, comb


class DeepseekV41HyperConnection(_DeepseekHyperConnection):
    def hc_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flattened = x.flatten(-2).float()
        rsqrt = torch.rsqrt(flattened.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flattened, hc_fn) * rsqrt
        return _hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.sinkhorn_iters, self.hc_eps)

    def hc_pre(self, x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=-2)
        return y.to(x.dtype)

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        if x.numel() == 0:
            # The native kernel requires non-empty dimensions; empty DP
            # ranks still participate in the surrounding collectives.
            return residual
        if self.hc_mult != 4 or x.size(-1) % 64 != 0:
            # The shared NPU kernel tiles 64 hidden elements and four streams.
            expanded = post.float().unsqueeze(-1) * x.float().unsqueeze(-2)
            mixed = torch.einsum("tjk,tkd->tjd", comb.float(), residual.float())
            return (expanded + mixed).to(x.dtype)
        # The shared kernel multiplies residual @ comb; V4.1 stores the
        # opposite matrix orientation. Transpose only this small hc x hc
        # matrix, retaining the fused FP32 accumulation for hidden states.
        return kernels.hc_post(
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post.unsqueeze(0),
            comb.transpose(-2, -1).contiguous().unsqueeze(0),
        ).squeeze(0)


class DeepseekV41Indexer(nn.Module):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        device: torch.device,
        quant_mode: str,
        owns_k: bool,
    ) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.owns_k = owns_k
        self.n_heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.wq_b = _make_v41_linear(
            cfg.q_lora_rank,
            self.n_heads * self.head_dim,
            quant_mode,
            dtype,
            device,
        )
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_heads, bias=False, dtype=dtype, device=device)
        if owns_k:
            self.wk = nn.Linear(cfg.head_dim, self.head_dim, bias=False, dtype=dtype, device=device)
            self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype, device)

    def process_weights_after_loading(self) -> None:
        if isinstance(self.wq_b, W8A8DynamicLinear):
            self.wq_b.process_weights_after_loading()


class DeepseekV41Attention(Attention):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        device: torch.device,
        mode: CSA2LayerMode,
        quant_mode: str = V41_QUANT_NONE,
    ) -> None:
        dtype = cfg.dtype
        tp = cfg.tp_size
        num_heads = cfg.n_heads // tp
        head_dim = cfg.head_dim
        super().__init__(
            num_heads=num_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            scale=head_dim**-0.5,
            sliding_window=cfg.sliding_window,
            layer_id=layer_id,
        )
        self.cfg = cfg
        self.mode = mode
        self.quant_mode = quant_mode
        self.num_heads_local = num_heads
        self.register_parameter(
            "attn_sink",
            nn.Parameter(torch.zeros(num_heads, dtype=torch.float32, device=device)),
        )
        self.attn_sink_loaded = False
        self.q_a_proj = _make_v41_linear(cfg.hidden_size, cfg.q_lora_rank, quant_mode, dtype, device)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dtype, device)
        self.q_b_proj = _make_v41_linear(cfg.q_lora_rank, num_heads * head_dim, quant_mode, dtype, device)
        self.kv_proj = _make_v41_linear(cfg.hidden_size, head_dim, quant_mode, dtype, device)
        self.kv_a_layernorm = RMSNorm(head_dim, cfg.rms_norm_eps, dtype, device)
        if cfg.o_groups % tp != 0:
            raise ValueError(
                f"DeepSeek-V4.1 o_groups ({cfg.o_groups}) must be divisible by tensor-parallel "
                f"size {tp}; the grouped o_a/o_b output projection cannot be sharded evenly"
            )
        self.n_local_groups = cfg.o_groups // tp
        self.o_lora_rank = cfg.o_lora_rank
        o_a_in = (cfg.n_heads * head_dim) // cfg.o_groups
        if quant_mode == V41_QUANT_ASCEND:
            self.o_a_proj = ColumnParallelLinear(
                o_a_in,
                (cfg.o_groups * cfg.o_lora_rank) // tp,
                tp,
                dtype=dtype,
                device=device,
            )
            self.o_b_proj = RowParallelLinear(
                (cfg.o_groups * cfg.o_lora_rank) // tp,
                cfg.hidden_size,
                tp,
                dtype=dtype,
                device=device,
                use_checkpoint_layout=True,
            )
        else:
            self.o_a_proj = nn.Linear(
                o_a_in,
                self.n_local_groups * cfg.o_lora_rank,
                bias=False,
                dtype=dtype,
                device=device,
            )
            self.o_b_proj = nn.Linear(
                self.n_local_groups * cfg.o_lora_rank,
                cfg.hidden_size,
                bias=False,
                dtype=dtype,
                device=device,
            )
        # Ratio-2 pooling stays FP32, including its projection parameters.
        if mode.is_full:
            ratio = mode.compress_ratio
            cmp_dtype = torch.float32 if ratio > 1 else dtype
            self.cmp_wkv = nn.Linear(cfg.hidden_size, head_dim, bias=False, dtype=cmp_dtype, device=device)
            if ratio > 1:
                self.cmp_wgate = nn.Linear(cfg.hidden_size, head_dim, bias=False, dtype=torch.float32, device=device)
            self.cmp_norm = RMSNorm(head_dim, cfg.rms_norm_eps, dtype, device)
        self.indexer: DeepseekV41Indexer | None = (
            DeepseekV41Indexer(cfg, device, quant_mode, owns_k=mode.is_full)
            if mode.is_full or mode.is_reindex
            else None
        )
        self._csa2_ctx: Csa2LayerContext | None = None

    def process_weights_after_loading(self) -> None:
        if self.quant_mode == V41_QUANT_ASCEND:
            for module in (self.q_a_proj, self.q_b_proj, self.kv_proj):
                module.process_weights_after_loading()
            if self.indexer is not None:
                self.indexer.process_weights_after_loading()

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        from xllm.python.attention.csa2_attention import (
            Csa2LayerContext,
            apply_interleaved_rope,
        )

        backend = get_forward_context().attention_backend
        execute_csa2 = getattr(backend, "execute_csa2_layer", None)
        if not callable(execute_csa2):
            raise RuntimeError("DeepSeek-V4.1 requires the CSA2 attention backend")
        num_tokens = hidden.size(0)
        qr = self.q_a_layernorm(self.q_a_proj(hidden))
        q = self.q_b_proj(qr).view(num_tokens, self.num_heads_local, self.head_dim)
        q = apply_interleaved_rope(q, positions, cos_sin_cache)
        kv = self.kv_a_layernorm(self.kv_proj(hidden))
        kv = apply_interleaved_rope(kv, positions, cos_sin_cache)
        kv = fp8_act_qdq(kv)
        self._csa2_ctx = Csa2LayerContext(
            x=hidden,
            qr=qr,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
        )
        attn_out = execute_csa2(q, kv, self)
        attn_out = apply_interleaved_rope(attn_out, positions, cos_sin_cache, inverse=True)
        out = attn_out.view(num_tokens, self.n_local_groups, -1)
        wo_a = self.o_a_proj.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o_low = torch.einsum("tgd,grd->tgr", out, wo_a)
        o = self.o_b_proj(o_low.reshape(num_tokens, -1))
        if self.cfg.tp_size > 1 and self.quant_mode != V41_QUANT_ASCEND:
            _distributed.tp_all_reduce(o)
        return o

    def compress_kv_score(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.mode.compress_ratio > 1:
            xf = x.float()
            return self.cmp_wkv(xf), self.cmp_wgate(xf)
        return self.cmp_wkv(x), None

    def compress_rmsnorm(self, v: torch.Tensor) -> torch.Tensor:
        return self.cmp_norm(v)

    def indexer_key(self, latent: torch.Tensor) -> torch.Tensor:
        k = self.indexer.wk(latent)
        return self.indexer.k_norm(k)

    def indexer_query(self, qr: torch.Tensor) -> torch.Tensor:
        return self.indexer.wq_b(qr).view(-1, self.indexer.n_heads, self.indexer.head_dim)

    def indexer_weights(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.indexer.head_dim**-0.5 * self.indexer.n_heads**-0.5
        return self.indexer.weights_proj(x) * scale


class DeepseekV41TorchMLP(nn.Module):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.swiglu_limit = cfg.swiglu_limit
        inter = cfg.intermediate_size
        self.w1 = nn.Linear(cfg.hidden_size, inter, bias=False, dtype=dtype, device=device)
        self.w3 = nn.Linear(cfg.hidden_size, inter, bias=False, dtype=dtype, device=device)
        self.w2 = nn.Linear(inter, cfg.hidden_size, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _swiglu_clamped(x, self.w1(x), self.w3(x), self.w2, self.swiglu_limit)


def _swiglu_clamped(
    x: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    w2: nn.Module,
    limit: float,
) -> torch.Tensor:
    gate = gate_proj.float()
    up = up_proj.float()
    if 0.0 < limit < 1_000_000.0:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    hidden = F.silu(gate) * up
    return w2(hidden.to(x.dtype))


class DeepseekV41MoE(nn.Module):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.cfg = cfg
        self.topk = cfg.n_activated_experts
        self.n_routed_experts = cfg.n_routed_experts
        self.routed_scaling = cfg.routed_scaling_factor
        self.norm_topk_prob = cfg.norm_topk_prob
        self.swiglu_limit = cfg.swiglu_limit
        self.image_token_id = cfg.image_token_id
        self.gate = nn.Linear(cfg.hidden_size, cfg.n_routed_experts, bias=False, dtype=dtype, device=device)
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(cfg.n_routed_experts, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.gate_bias_vl = nn.Parameter(
            torch.zeros(cfg.n_routed_experts, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.gate_bias_vl_loaded = False
        inter = cfg.moe_intermediate_size
        hidden = cfg.hidden_size
        ep_size = cfg.ep_size if cfg.ep_size > 0 else 1
        ep_rank = cfg.ep_rank if cfg.ep_size > 0 else 0
        if cfg.n_routed_experts % ep_size != 0:
            raise ValueError(
                f"deepseek v4.1 torch MoE requires n_routed_experts divisible by ep_size, "
                f"got {cfg.n_routed_experts} experts and ep_size={ep_size}"
            )
        self.ep_size = ep_size
        self.num_experts_per_rank = cfg.n_routed_experts // ep_size
        self.start_expert_id = ep_rank * self.num_experts_per_rank
        self.experts_w13 = nn.Parameter(
            torch.empty(self.num_experts_per_rank, 2 * inter, hidden, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.experts_w2 = nn.Parameter(
            torch.empty(self.num_experts_per_rank, hidden, inter, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.shared_w1 = nn.Linear(hidden, inter, bias=False, dtype=dtype, device=device)
        self.shared_w2 = nn.Linear(inter, hidden, bias=False, dtype=dtype, device=device)
        self.shared_w3 = nn.Linear(hidden, inter, bias=False, dtype=dtype, device=device)

    def _selection_logits(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.gate.weight.float())
        scores = F.softplus(scores).sqrt()
        bias = self.e_score_correction_bias
        if input_ids is not None and self.gate_bias_vl_loaded:
            image_mask = input_ids.reshape(-1) == self.image_token_id
            bias = torch.where(image_mask.unsqueeze(-1), self.gate_bias_vl, self.e_score_correction_bias)
        return scores + bias, scores

    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        shape = hidden.shape
        x = hidden.reshape(-1, self.cfg.hidden_size)
        logits, scores = self._selection_logits(x, input_ids)
        x, scatter_state = dp_gather_tokens(x, self.cfg.dp_size, self.cfg.dp_rank)
        if self.cfg.dp_size > 1:
            gate_values, _ = dp_gather_tokens(torch.cat((logits, scores), dim=-1), self.cfg.dp_size, self.cfg.dp_rank)
            logits, scores = gate_values.chunk(2, dim=-1)
        # Selection bias changes the chosen experts, not their routing weights.
        indices = logits.topk(self.topk, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling
        y = kernels.grouped_moe_bf16(
            x,
            weights,
            indices.to(torch.int32),
            self.experts_w13.transpose(1, 2),
            self.experts_w2.transpose(1, 2),
            self.n_routed_experts,
            self.start_expert_id,
            self.num_experts_per_rank,
            swiglu_limit=self.swiglu_limit,
            router_weight_before_down=True,
        )
        if self.ep_size > 1:
            _distributed.moe_ep_all_reduce(y)
        y += _swiglu_clamped(x, self.shared_w1(x), self.shared_w3(x), self.shared_w2, self.swiglu_limit).float()
        return scatter_state.scatter(y.type_as(x)).view(shape)


class DeepseekV41DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        device: torch.device,
        mode: CSA2LayerMode,
        quant_mode: str = V41_QUANT_NONE,
        engram_layout: EngramLayout | None = None,
        engram_gate_unrotate: torch.Tensor | None = None,
    ) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.hc = DeepseekV41HyperConnection(cfg, device)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.self_attn = DeepseekV41Attention(cfg, layer_id, device, mode, quant_mode)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.engram: Engram | None = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = Engram(
                engram_layout,
                engram_layout.layer_ids.index(layer_id),
                cfg.hidden_size,
                cfg.hc_mult,
                cfg.rms_norm_eps,
                cfg.tp_size,
                cfg.tp_rank,
                dtype,
                device,
                storage=ENGRAM_STORAGE_INT8 if quant_mode == V41_QUANT_ASCEND else ENGRAM_STORAGE_FP8,
                gate_unrotate=engram_gate_unrotate,
            )
        is_dense = (layer_id < cfg.first_k_dense_replace) or (
            cfg.moe_layer_freq > 1 and layer_id % cfg.moe_layer_freq != 0
        )
        if is_dense:
            if quant_mode == V41_QUANT_ASCEND:
                self.mlp: nn.Module = DeepseekV3MLP(cfg, device)
            else:
                self.mlp = DeepseekV41TorchMLP(cfg, device)
        elif quant_mode == V41_QUANT_ASCEND:
            self.mlp = DeepseekV4MoE(cfg, layer_id, device)
        else:
            self.mlp = DeepseekV41MoE(cfg, device)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        input_ids: torch.Tensor,
        pre_mix: torch.Tensor,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Engram injection happens between the previous sublayer's post and
        # this block's pre, on the full hc stream, so the mix coefficients
        # see the injected stream.
        if self.engram is not None and engram_hashes is not None:
            hidden = self.engram(
                hidden,
                engram_hashes[:, self.engram.layer_hash_index],
                engram_mask,
            )
        residual = hidden
        attn_pre, attn_post, attn_comb = self.hc.hc_mixes(
            hidden, self.hc.hc_attn_fn, self.hc.hc_attn_scale, self.hc.hc_attn_base
        )
        x = self.hc.hc_pre(hidden, pre_mix)
        x = self.input_layernorm(x)
        x = self.self_attn(x, positions, cos_sin_cache)
        hidden = self.hc.hc_post(x, residual, attn_post, attn_comb)

        residual = hidden
        ffn_pre, ffn_post, ffn_comb = self.hc.hc_mixes(
            hidden, self.hc.hc_ffn_fn, self.hc.hc_ffn_scale, self.hc.hc_ffn_base
        )
        x = self.hc.hc_pre(hidden, attn_pre)
        x = self.post_attention_layernorm(x)
        x = self.mlp(x, input_ids) if isinstance(self.mlp, (DeepseekV41MoE, DeepseekV4MoE)) else self.mlp(x)
        hidden = self.hc.hc_post(x, residual, ffn_post, ffn_comb)
        return hidden, ffn_pre


class DeepseekV41Model(nn.Module):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        device: torch.device,
        quant_mode: str = V41_QUANT_NONE,
    ) -> None:
        dtype = cfg.dtype
        super().__init__()
        if cfg.cp_size > 1:
            raise NotImplementedError(
                "DeepSeek-V4.1 context parallelism is scheduled with the Phase-6 distributed work"
            )
        self.cfg = cfg
        layer_modes = _build_csa2_layer_modes(cfg)
        engram_layout = None
        self.engram_hash: EngramHashState | None = None
        self.engram_gate_unrotate = None
        if cfg.engram_layer_ids:
            if cfg.engram_pad_token_id < 0:
                raise ValueError(
                    "DeepSeek-V4.1 engram is enabled (engram_layer_ids="
                    f"{cfg.engram_layer_ids}) but engram_pad_token_id is unset"
                )
            engram_layout = EngramLayout(
                cfg.engram_layer_ids,
                cfg.engram_num_embeddings,
                cfg.engram_max_ngram_size,
                cfg.engram_n_heads,
                cfg.engram_head_dim,
                cfg.engram_vocab_size,
                cfg.engram_compressed_vocab_size,
                cfg.engram_pad_token_id,
            )
            self.engram_hash = EngramHashState.from_checkpoint(engram_layout, cfg.vocab_size, cfg.model_path).to(device)
            if quant_mode == V41_QUANT_ASCEND:
                # QuaRot exports need the unrotated residual stream for the Engram gate.
                self.engram_gate_unrotate = load_quarot_gate_unrotate(cfg.model_path, device)
        tp = cfg.tp_size
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // tp, tp, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(
                    cfg,
                    i,
                    device,
                    mode,
                    quant_mode,
                    engram_layout,
                    engram_gate_unrotate=self.engram_gate_unrotate,
                )
                for i, mode in enumerate(layer_modes)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.rotary = RotaryEmbedding(
            cfg.qk_rope_head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype=torch.float32,
            device="cpu",
        ).to(device)
        self.compress_rotary = DeepseekV4RotaryEmbedding(
            cfg.qk_rope_head_dim,
            cfg.max_position_embeddings,
            cfg.rope_scaling_factor,
            cfg.compress_rope_theta,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
            cfg.original_max_position_embeddings,
            dtype=torch.float32,
            device=device,
        )

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        positions = positions.to(torch.int64).contiguous()
        context = get_forward_context()
        backend = cast("Csa2AttentionBackend", context.attention_backend)
        metadata = context.metadata
        graph_mode = bool(getattr(metadata, "dsa_graph_mode", False))
        if not (graph_mode and getattr(metadata, "dsa_metadata", None) is not None):
            prepare_dsa = getattr(backend, "prepare_dsa_metadata_for_forward", None)
            if prepare_dsa is None:
                raise RuntimeError("DeepSeek-V4.1 requires prepare_dsa_metadata_for_forward")
            backend.reset_forward(metadata)
            metadata.dsa_graph_mode = graph_mode
            metadata.dsa_positions = positions
            prepare_dsa(metadata)

        layers = cast("Sequence[DeepseekV41DecoderLayer]", self.layers)
        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        hash_state = self.engram_hash
        if hash_state is not None and (dsa := cast("DsaMetadata | None", metadata.dsa_metadata)) is not None:
            swa_group = backend.swa_group_metadata(dsa)
            if swa_group is not None and hash_state.ensure_cache(swa_group.cache):
                seq_lens_q = dsa.seq_lens_q.reshape(-1).to(torch.int64)
                q_cu = torch.cat((torch.zeros(1, dtype=torch.int64, device=seq_lens_q.device), seq_lens_q.cumsum(0)))
                dead = image_sentinel_mask(input_ids)
                engram_hashes = hash_state(
                    input_ids,
                    positions,
                    q_cu,
                    dead,
                    swa_group.slot_mapping,
                    swa_group.block_table,
                    swa_group.block_size,
                )
                engram_mask = ~dead
                for layer in layers:
                    engram = layer.engram
                    if engram is not None:
                        engram.prepare_embeddings(engram_hashes[:, engram.layer_hash_index].to(torch.int64))

        hidden = hidden.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
        pre_mix = torch.zeros(hidden.shape[:2], dtype=torch.float32, device=hidden.device)
        pre_mix[:, 0] = 1.0
        for layer_id, layer in enumerate(layers):
            layer_cos_sin_cache = (
                self.compress_rotary.cos_sin_cache if layer.self_attn.mode.is_csa2 else self.rotary.cos_sin_cache
            )
            hidden, pre_mix = layer(
                hidden,
                positions,
                layer_cos_sin_cache,
                input_ids,
                pre_mix,
                engram_hashes,
                engram_mask,
            )
            record_layer_event(layer_id)
        merged = layers[-1].hc.hc_pre(hidden, pre_mix)
        return self.norm(merged)


class DeepseekV41ForCausalLM(PyModelBase):
    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.cfg = DeepseekV41Config.from_dict(config, parallel_config)
        self.quant_mode = _detect_v41_quant_mode(self.cfg.model_path)
        self.model = DeepseekV41Model(self.cfg, device, self.quant_mode)
        if self.model.engram_gate_unrotate is not None:
            self.hidden_rotation = self.model.engram_gate_unrotate.T
        tp = self.cfg.tp_size
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=device,
        )

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        loader = W8A8WeightLoader(self, state_dicts, self.cfg.tp_size, self.cfg.tp_rank)
        norm = loader.get_tensor("norm.weight")
        head_key = _require_checkpoint_key(
            loader,
            ("lm_head.weight", "model.lm_head.weight", "model.head.weight", "head.weight"),
            "checkpoint output-head weight",
        )
        head = loader.get_tensor(head_key)

        if self.quant_mode == V41_QUANT_ASCEND:
            self._load_weights_ascend(loader)
        else:
            self._load_weights_torch(loader)

        loader.copy_in("model.norm.weight", norm)
        loader.copy_in("lm_head.weight", loader.shard(head, dim=0))

    def _load_weights_torch(self, loader: W8A8WeightLoader) -> None:
        cfg = self.cfg
        is_fp8 = self.quant_mode == V41_QUANT_FP8

        def _linear(ckpt_prefix: str, param_prefix: str, shard_dim: int | None = None) -> None:
            weight = loader.get_tensor(ckpt_prefix + ".weight")
            if is_fp8:
                scale = loader.get_tensor(ckpt_prefix + ".scale")
                weight = dequant_fp8_block(weight, scale)
            if shard_dim is not None:
                weight = loader.shard(weight, dim=shard_dim)
            loader.copy_in(param_prefix + ".weight", weight)

        loader.copy_in(
            "model.embed_tokens.weight",
            loader.shard(loader.get_tensor("embed.weight"), dim=1),
        )
        for i in range(cfg.n_layers):
            ck = f"layers.{i}."
            pm = f"model.layers.{i}."
            for ckpt_name, param_name, shard_dim in (
                ("attn.wq_a", "self_attn.q_a_proj", None),
                ("attn.wq_b", "self_attn.q_b_proj", 0),
                ("attn.wkv", "self_attn.kv_proj", None),
                ("attn.wo_a", "self_attn.o_a_proj", 0),
                ("attn.wo_b", "self_attn.o_b_proj", 1),
            ):
                _linear(ck + ckpt_name, pm + param_name, shard_dim)
            loader.copy_in(
                pm + "self_attn.q_a_layernorm.weight",
                loader.get_tensor(ck + "attn.q_norm.weight"),
            )
            loader.copy_in(
                pm + "self_attn.kv_a_layernorm.weight",
                loader.get_tensor(ck + "attn.kv_norm.weight"),
            )
            self._load_attention_extras(loader, i, _linear)
            mlp = self.model.layers[i].mlp
            if isinstance(mlp, DeepseekV41MoE):
                self._load_torch_moe(loader, i)
                for name in ("w1", "w2", "w3"):
                    _linear(ck + f"ffn.shared_experts.{name}", pm + f"mlp.shared_{name}")
            elif isinstance(mlp, DeepseekV41TorchMLP):
                for name in ("w1", "w2", "w3"):
                    _linear(ck + f"ffn.{name}", pm + f"mlp.{name}")
            self._load_engram(loader, i)

    def _load_torch_moe(self, loader: W8A8WeightLoader, layer_id: int) -> None:
        layer = cast("DeepseekV41DecoderLayer", cast("DeepseekV41Model", self.model).layers[layer_id])
        mlp = cast("DeepseekV41MoE", layer.mlp)
        ck = f"layers.{layer_id}.ffn."
        pm = f"model.layers.{layer_id}.mlp."
        is_fp8 = self.quant_mode == V41_QUANT_FP8
        gate = loader.get_tensor(ck + "gate.weight")
        bias = loader.get_tensor(ck + "gate.bias")
        loader.copy_in(pm + "gate.weight", gate)
        loader.copy_in(pm + "e_score_correction_bias", bias)
        if loader.has(ck + "gate.bias_vl"):
            loader.copy_in(pm + "gate_bias_vl", loader.get_tensor(ck + "gate.bias_vl"))
            mlp.gate_bias_vl_loaded = True
        gate_and_up_slots = mlp.experts_w13.data
        inter = gate_and_up_slots.shape[1] // 2
        for local_slot in range(mlp.num_experts_per_rank):
            expert = mlp.start_expert_id + local_slot
            for name, target in (
                ("w1", gate_and_up_slots[local_slot, :inter]),
                ("w2", mlp.experts_w2.data[local_slot]),
                ("w3", gate_and_up_slots[local_slot, inter:]),
            ):
                prefix = ck + f"experts.{expert}.{name}"
                weight = loader.get_tensor(prefix + ".weight")
                if is_fp8:
                    weight = dequant_fp4_group(
                        weight,
                        loader.get_tensor(prefix + ".scale"),
                    )
                target.copy_(weight.to(target.dtype))

    def _load_engram(self, loader: W8A8WeightLoader, layer_id: int) -> None:
        layer = cast("DeepseekV41DecoderLayer", cast("DeepseekV41Model", self.model).layers[layer_id])
        if layer.engram is None:
            return
        embed = layer.engram.embed_tokens
        ck = f"layers.{layer_id}.engram."
        pm = f"model.layers.{layer_id}.engram."
        int8_storage = embed.storage == ENGRAM_STORAGE_INT8

        table = loader.get_tensor(ck + "embed.weight")
        if int8_storage:
            if table.dtype == torch.uint8:
                table = table.view(torch.int8)
            if table.dtype != torch.int8:
                raise NotImplementedError(f"engram table {ck} has dtype {table.dtype}; expected int8_sym export")
        elif table.element_size() == 1:
            table = table.view(torch.uint8)

        if table.size(0) < embed.num_embeddings:
            raise ValueError(f"engram table {ck} has {table.size(0)} rows, config declares {embed.num_embeddings}")

        scale = loader.get_tensor(ck + "embed.scale")
        if int8_storage:
            if scale.dtype != torch.float32:
                raise NotImplementedError(
                    f"engram table scale {ck} has dtype {scale.dtype}; expected float32 group scales of the int8_sym export"
                )
        elif scale.element_size() == 1:
            scale = scale.view(torch.uint8)

        wkv = loader.get_tensor(ck + "wkv.weight")
        wkv_scale = loader.get_tensor(ck + "wkv.scale") if self.quant_mode == V41_QUANT_FP8 else None
        q_weight = loader.get_tensor(ck + "q_weight")
        k_weight = loader.get_tensor(ck + "k_weight")

        rows = embed.part_num_embeddings
        if rows > 0:
            start = embed.vocab_start
            local_scale = scale.narrow(0, start, rows)
            if not int8_storage:
                _validate_ue8m0_scale_bytes(local_scale)
            # Direct H2D copy from mmap avoids materializing another device shard.
            embed.weight.data.copy_(table.narrow(0, start, rows))
            embed.weight_scale.data.copy_(local_scale)

        if wkv_scale is not None:
            wkv = dequant_fp8_block(wkv, wkv_scale)
        loader.copy_in(pm + "wkv.weight", wkv)
        loader.copy_in(pm + "q_weight", q_weight)
        loader.copy_in(pm + "k_weight", k_weight)

    def _load_weights_ascend(self, loader: W8A8WeightLoader) -> None:
        load_w8a8 = partial(
            load_w8a8_dynamic_projection,
            loader,
            require_weight_and_scale=True,
            fill_missing_offset=True,
            description="DeepSeek-V4.1 W8A8",
        )

        loader.copy_in(
            "model.embed_tokens.weight",
            loader.shard(loader.get_tensor("embed.weight"), dim=1),
        )
        for i, module in enumerate(cast("DeepseekV41Model", self.model).layers):
            layer = cast("DeepseekV41DecoderLayer", module)
            ck = f"layers.{i}."
            pm = f"model.layers.{i}."
            attn = layer.self_attn
            load_w8a8(ck + "attn.wq_a", pm + "self_attn.q_a_proj")
            load_w8a8(
                ck + "attn.wq_b",
                pm + "self_attn.q_b_proj",
                {"weight": 0, "weight_scale": 0, "weight_offset": 0},
            )
            load_w8a8(ck + "attn.wkv", pm + "self_attn.kv_proj")
            loader.load_projection(ck + "attn.wo_a", pm + "self_attn.o_a_proj", ("weight",), {"weight": 0})
            loader.load_projection(ck + "attn.wo_b", pm + "self_attn.o_b_proj", ("weight",), {"weight": 1})
            loader.copy_in(
                pm + "self_attn.q_a_layernorm.weight",
                loader.get_tensor(ck + "attn.q_norm.weight"),
            )
            loader.copy_in(
                pm + "self_attn.kv_a_layernorm.weight",
                loader.get_tensor(ck + "attn.kv_norm.weight"),
            )
            self._load_attention_extras(loader, i, load_w8a8)
            attn.process_weights_after_loading()
            mlp = cast("DeepseekV4MoE | DeepseekV3MLP", layer.mlp)
            if isinstance(mlp, DeepseekV4MoE):
                DeepseekV4ForCausalLM._load_dsv4_moe(mlp, loader, ck, i)
            else:
                DeepseekV4ForCausalLM._load_dsv4_dense_mlp(loader, ck, i)
            mlp.process_weights_after_loading()
            self._load_engram(loader, i)

    def _load_attention_extras(
        self,
        loader: W8A8WeightLoader,
        layer_id: int,
        load_indexer_projection: Callable[[str, str], None],
    ) -> None:
        cfg = self.cfg
        layer = cast("DeepseekV41DecoderLayer", cast("DeepseekV41Model", self.model).layers[layer_id])
        attn = layer.self_attn
        ck = f"layers.{layer_id}."
        pm = f"model.layers.{layer_id}."
        sink_key = _find_checkpoint_key(loader, (ck + "attn.attn_sink", ck + "attn.attn_sink.weight"))
        if sink_key is not None:
            sink = loader.get_tensor(sink_key)
            if sink.dim() == 1 and sink.size(0) == cfg.n_heads and cfg.tp_size > 1:
                # Preserve already-local sinks; shard full per-head checkpoints.
                sink = loader.shard(sink, dim=0)
            loader.copy_in(pm + "self_attn.attn_sink", sink)
            attn.attn_sink_loaded = True
        for source, target in (
            ("attn_norm.weight", "input_layernorm.weight"),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
        ):
            loader.copy_in(pm + target, loader.get_tensor(ck + source))
        for part in ("attn", "ffn"):
            for suffix in ("fn", "scale", "base"):
                name = f"hc_{part}_{suffix}"
                loader.copy_in(pm + "hc." + name, loader.get_tensor(ck + name))
        if attn.mode.is_full:
            loader.copy_in(
                pm + "self_attn.cmp_wkv.weight",
                loader.get_tensor(ck + "attn.compressor.wkv.weight"),
            )
            if attn.mode.compress_ratio > 1:
                loader.copy_in(
                    pm + "self_attn.cmp_wgate.weight",
                    loader.get_tensor(ck + "attn.compressor.wgate.weight"),
                )
            loader.copy_in(
                pm + "self_attn.cmp_norm.weight",
                loader.get_tensor(ck + "attn.compressor.norm.weight"),
            )
        if attn.indexer is not None:
            load_indexer_projection(ck + "attn.indexer.wq_b", pm + "self_attn.indexer.wq_b")
            loader.copy_in(
                pm + "self_attn.indexer.weights_proj.weight",
                loader.get_tensor(ck + "attn.indexer.weights_proj.weight"),
            )
            if attn.indexer.owns_k:
                loader.copy_in(
                    pm + "self_attn.indexer.wk.weight",
                    loader.get_tensor(ck + "attn.indexer.wk.weight"),
                )
                loader.copy_in(
                    pm + "self_attn.indexer.k_norm.weight",
                    loader.get_tensor(ck + "attn.indexer.k_norm.weight"),
                )


_FP4_E2M1_MAX = 6.0
_FP8_AMAX_FLOOR = 1e-4
_FP4_E8M0_AMAX_FLOOR = 6.0 * (2.0**-126)
_FP4_E4M3_AMAX_FLOOR = 6.0 * (2.0**-9)

_FP4_NIBBLE_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_POSITIVE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Round-half-to-even index on the positive grid for each exact midpoint
# (0.75 -> 1.0, 1.75 -> 2.0, 3.5 -> 4.0, ... : ties go to the even mantissa).
_E2M1_MIDPOINT_EVEN_INDEX = (0, 2, 2, 4, 4, 6, 6)


def dequant_fp8_block(
    weight_e4m3: torch.Tensor,
    scale_u8: torch.Tensor,
) -> torch.Tensor:
    if weight_e4m3.ndim != 2:
        raise ValueError(f"weight must be 2-D [out, in], got ndim={weight_e4m3.ndim}")
    block_size = 32
    out_dim, in_dim = weight_e4m3.shape
    expected_shape = (
        (out_dim + block_size - 1) // block_size,
        (in_dim + block_size - 1) // block_size,
    )
    if tuple(scale_u8.shape) != expected_shape:
        raise ValueError(
            f"scale shape {tuple(scale_u8.shape)} does not match expected "
            f"{expected_shape} for weight [{out_dim}, {in_dim}] with block {block_size}"
        )
    scale = ue8m0_to_scale(scale_u8)
    scale = scale.repeat_interleave(block_size, dim=0)
    scale = scale.repeat_interleave(block_size, dim=1)[:out_dim, :in_dim]
    return (_e4m3_to_float(weight_e4m3) * scale).to(torch.bfloat16)


def dequant_fp4_group(weight_i8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    if weight_i8.element_size() != 1:
        raise ValueError(f"expected 1-byte packed fp4 storage, got {weight_i8.dtype}")
    group = 32
    in_dim = 2 * weight_i8.size(-1)
    expected_groups = (in_dim + group - 1) // group
    if scale_u8.size(-1) != expected_groups:
        raise ValueError(
            f"scale has {scale_u8.size(-1)} groups, expected {expected_groups} for K={in_dim} with group={group}"
        )
    scale = ue8m0_to_scale(scale_u8)
    packed = weight_i8 if weight_i8.dtype == torch.uint8 else weight_i8.view(torch.uint8)
    table = torch.tensor(_FP4_NIBBLE_VALUES, dtype=torch.float32, device=packed.device)
    unpacked = torch.stack((table[(packed & 0x0F).to(torch.int64)], table[(packed >> 4).to(torch.int64)]), dim=-1)
    scale = scale.repeat_interleave(group, dim=-1)[..., :in_dim]
    return (unpacked.flatten(-2) * scale).to(torch.bfloat16)


def fp8_act_qdq(x: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    grouped = x.float().contiguous().unflatten(-1, (-1, 32))
    amax = grouped.abs().amax(dim=-1).clamp_min(_FP8_AMAX_FLOOR)
    scale = _pow2(_log2_ceil(amax * (1.0 / _E4M3_MAX)))
    normalized = torch.clamp(grouped / scale.unsqueeze(-1), -_E4M3_MAX, _E4M3_MAX)
    y = _round_e4m3(normalized) * scale.unsqueeze(-1)
    return y.flatten(-2).to(orig_dtype)


def fp4_act_qdq_e8m0(x: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    grouped = x.float().contiguous().unflatten(-1, (-1, 32))
    amax = grouped.abs().amax(dim=-1).clamp_min(_FP4_E8M0_AMAX_FLOOR)
    scale = _pow2(_log2_ceil(amax * (1.0 / _FP4_E2M1_MAX)))
    normalized = torch.clamp(grouped / scale.unsqueeze(-1), -_FP4_E2M1_MAX, _FP4_E2M1_MAX)
    y = _round_e2m1(normalized) * scale.unsqueeze(-1)
    return y.flatten(-2).to(orig_dtype)


def fp4_act_qdq_e4m3_scale(x: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    grouped = x.float().contiguous().unflatten(-1, (-1, 16))
    amax = grouped.abs().amax(dim=-1).clamp_min(_FP4_E4M3_AMAX_FLOOR)
    scale = _round_e4m3(amax / _FP4_E2M1_MAX)
    normalized = torch.clamp(grouped / scale.unsqueeze(-1), -_FP4_E2M1_MAX, _FP4_E2M1_MAX)
    y = _round_e2m1(normalized) * scale.unsqueeze(-1)
    return y.flatten(-2).to(orig_dtype)


def _log2_ceil(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    has_mantissa = (bits & 0x7FFFFF) != 0
    return exponent - 127 + has_mantissa.to(torch.int32)


def _pow2(exponent: torch.Tensor) -> torch.Tensor:
    bits = (exponent + 127) << 23
    return bits.contiguous().view(torch.float32)


_E2M1_TABLE_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _e2m1_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _E2M1_TABLE_CACHE.get(device)
    if cached is None:
        cached = (
            torch.tensor(_E2M1_POSITIVE_VALUES, dtype=torch.float32, device=device),
            torch.tensor(_E2M1_MIDPOINTS, dtype=torch.float32, device=device),
            torch.tensor(_E2M1_MIDPOINT_EVEN_INDEX, dtype=torch.int64, device=device),
        )
        _E2M1_TABLE_CACHE[device] = cached
    return cached


def _round_e2m1(x: torch.Tensor) -> torch.Tensor:
    positive, midpoints, even_index = _e2m1_tables(x.device)
    magnitude = x.abs().clamp(max=_FP4_E2M1_MAX)
    index = torch.searchsorted(midpoints, magnitude, right=False)
    clipped = index.clamp(max=len(_E2M1_MIDPOINTS) - 1)
    is_tie = magnitude == midpoints[clipped]
    rounded_index = torch.where(is_tie, even_index[clipped], index)
    rounded = positive[rounded_index]
    return torch.where(x < 0, -rounded, rounded)


_E4M3_MAX = 448.0
_E4M3_SUBNORMAL_THRESHOLD = 2.0**-6


def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    magnitude = x.abs().clamp(max=_E4M3_MAX)
    # NPU has no frexp kernel; bit inspection avoids a synchronous CPU fallback during capture.
    bits = magnitude.view(torch.int32)
    exp_field = (bits >> 23) & 0xFF
    exponent = torch.where(exp_field > 0, exp_field - 126, 0).to(magnitude.dtype)
    step = torch.exp2(exponent - 4.0)
    q = torch.round(magnitude / step)
    normal_val = q * step
    q_sub = torch.round(magnitude / _E4M3_SUBNORMAL_STEP)
    sub_val = q_sub * _E4M3_SUBNORMAL_STEP
    val = torch.where(magnitude < _E4M3_SUBNORMAL_THRESHOLD, sub_val, normal_val)
    # NPU lacks copysign; signed zero differences disappear on the E4M3 grid.
    return torch.where(x < 0, -val, val)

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

"""DeepSeek-V4 Python model (DSA sparse attention, TORCH backend).

Structural port of the C++ ``DeepseekV4ModelImpl`` /
``DeepseekV4DecoderLayerImpl`` / ``DSAttentionImpl`` (xllm/models/llm/
deepseek_v4.h, xllm/core/layers/deepseek_v4_decoder_layer.cpp,
xllm/core/layers/npu_torch/deepseek_sparse_attention.cpp). Reuses the W8A8
linear / MLP / MoE / YaRN-RoPE / weight-loader primitives from
``deepseek_v32`` and adds the DeepSeek-V4-specific pieces:

  * ``DeepseekV4Config`` -- reads the DSV4 fields (compress_ratios, window_size,
    o_lora_rank, o_groups, hc_*, index_*).
  * HyperConnection residual path (hc_pre / hc_post).
  * ``DeepseekV4Attention`` -- q_a/kv projections + RoPE, hands q/kv to the
    DSA attention backend (``backend.execute``), two-stage o_a/o_b output proj.
  * ``DeepseekV4Indexer`` -- Hadamard rotation + compressor + quantized
    lightning indexer.
  * ``DeepseekV4ForCausalLM`` -- ``load_weights`` reusing ``W8A8WeightLoader``.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Sequence, TypeVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from xllm_kernel.ops.gemm import grouped_matmul, pack_fractal_nz
from xllm_kernel.ops.moe import dispatch_ffn_combine, has_dispatch_ffn_combine, moe_init_routing_v2, moe_token_unpermute
from xllm_kernel.ops.normalization import has_rms_norm_cast, rms_norm_cast

if TYPE_CHECKING:
    from xllm.python.attention.csa_attention import DsaAttentionBackend

from xllm.python import distributed, kernels
from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa_attention import (
    _CompressedAttentionCacheMapping,
    _get_layer_cache_tensor,
    scatter_by_slot,
)
from xllm.python.attention.dsa_metadata import DsaMetadata
from xllm.python.kernels_npu.moe import moe_gating_top_k_hash
from xllm.python.kernels_npu.normalization import rms_norm_dynamic_quant
from xllm.python.layers.attention import Attention
from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.layernorm import RMSNorm
from xllm.python.layers.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.moe_parallel import TokenParallelLayout, dp_gather_tokens, shared_expert_stream
from xllm.python.model_executor.cp_utils import cp_host_seq_lens
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    in_acl_graph,
    record_layer_event,
)
from xllm.python.model_executor.v4_cp_context import DeepseekV4CpContext, build_deepseek_v4_cp_context
from xllm.python.model_loader import StateDictLike, W8A8WeightLoader
from xllm.python.model_loader.module_loaders import load_w8a8_dynamic_projection
from xllm.python.model_loader.sharding import mla_head_split
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import PyModelBase
from xllm.python.models.base import pick_config_value as _pick
from xllm.python.models.deepseek_v32 import (
    DeepseekV3MLP,
    DeepseekYarnRotaryEmbedding,
    W8A8DynamicLinear,
    create_hadamard_matrix,
)

_DSV4_COMPRESSOR_WKV_ALIASES = (
    "wkv.weight",
    "wkv",
    "wkv.linear.weight",
    "wkv_proj.weight",
    "kv_proj.weight",
)

_DSV4_COMPRESSOR_WK_ALIASES = ("wk.weight", "wk", "k_proj.weight")

_DSV4_COMPRESSOR_WV_ALIASES = ("wv.weight", "wv", "v_proj.weight")

_DSV4_COMPRESSOR_PROBES = _DSV4_COMPRESSOR_WKV_ALIASES + _DSV4_COMPRESSOR_WK_ALIASES

_DSV4_COMPRESSOR_PARAMETER_ALIASES = {
    "wgate.weight": (
        "wgate.weight",
        "wgate",
        "wgate.linear.weight",
        "gate.weight",
        "score_proj.weight",
    ),
    "ape": ("ape", "ape.weight", "position_bias", "rope_bias"),
    "norm.weight": (
        "norm.weight",
        "norm",
        "layer_norm.weight",
        "rms_norm.weight",
    ),
}


def _find_checkpoint_key(loader: W8A8WeightLoader, candidates: Sequence[str]) -> str | None:
    return next((name for name in candidates if loader.has(name)), None)


def _require_checkpoint_key(
    loader: W8A8WeightLoader,
    candidates: Sequence[str],
    description: str,
) -> str:
    key = _find_checkpoint_key(loader, candidates)
    if key is None:
        expected = ", ".join(candidates)
        raise KeyError(f"{description} not found; expected one of: {expected}")
    return key


def _require_shape(
    tensor: torch.Tensor,
    expected_shape: tuple[int, ...],
    tensor_name: str,
) -> None:
    actual_shape = tuple(tensor.shape)
    if actual_shape != expected_shape:
        raise ValueError(f"DeepSeek-V4 tensor {tensor_name} has shape {actual_shape}, expected {expected_shape}")


def _find_checkpoint_prefix(
    loader: W8A8WeightLoader,
    candidates: Sequence[str],
    probes: Sequence[str],
) -> str | None:
    return next(
        (prefix for prefix in candidates if any(loader.has(prefix + probe) for probe in probes)),
        None,
    )


_DSV4_MLP_NAME_SCHEMES = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
)


def _resolve_mlp_projection_names(
    loader: W8A8WeightLoader,
    checkpoint_prefix: str,
    *fallback_prefixes: str,
) -> tuple[str, tuple[str, str, str]]:
    for prefix in (checkpoint_prefix, *fallback_prefixes):
        for names in _DSV4_MLP_NAME_SCHEMES:
            if all(loader.has(prefix + name + ".weight") for name in names):
                return prefix, names
    expected = " or ".join("/".join(names) for names in _DSV4_MLP_NAME_SCHEMES)
    prefixes = " or ".join((checkpoint_prefix, *fallback_prefixes))
    message = f"DeepSeek-V4 MLP projections not found under {prefixes}; expected {expected}"
    raise KeyError(message)


def _compress_kv(
    hidden: torch.Tensor,
    *,
    kv_state: torch.Tensor | None,
    score_state: torch.Tensor | None,
    dsa: DsaMetadata,
    layer_id: int,
    kv_cache_idx: int,
    score_cache_idx: int,
    wkv: torch.Tensor | None,
    wgate: torch.Tensor | None,
    ape: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor | None:
    """Run a DSV4 compressor with caller-owned weights and cache state."""
    if kv_state is None or score_state is None:
        return None
    if wkv is None or wgate is None or norm_weight is None:
        raise RuntimeError("compressor weights must be processed before forward")

    compress_ratio = ape.size(0)
    if compress_ratio == 4:
        cos_table = dsa.c4_cos
        sin_table = dsa.c4_sin
    else:
        cos_table = dsa.c128_cos
        sin_table = dsa.c128_sin
    if cos_table is None or sin_table is None:
        return None

    block_tables = dsa.block_tables
    kv_block_table = _get_layer_cache_tensor(block_tables, layer_id, kv_cache_idx)
    score_block_table = _get_layer_cache_tensor(block_tables, layer_id, score_cache_idx)

    cp_ctx = dsa.v4_cp_context
    seq_q = cp_ctx.global_q_cu_seq_lens if cp_ctx is not None else dsa.actual_seq_lengths_query
    start_pos = dsa.start_pos.contiguous() if dsa.start_pos.numel() > 0 else None
    compressed_kv, _, _, _, _ = kernels.compressor(
        x=hidden.to(torch.bfloat16).contiguous(),
        wkv=wkv,
        wgate=wgate,
        kv_state=kv_state,
        score_state=score_state,
        ape=ape,
        norm_weight=norm_weight,
        rope_sin=sin_table.to(device=hidden.device, dtype=torch.bfloat16).contiguous(),
        rope_cos=cos_table.to(device=hidden.device, dtype=torch.bfloat16).contiguous(),
        kv_block_table=kv_block_table,
        score_block_table=score_block_table,
        cu_seqlens=seq_q.contiguous(),
        seqused=None,
        start_pos=start_pos,
        rope_head_dim=cos_table.size(-1),
        cmp_ratio=compress_ratio,
        coff=2 if compress_ratio == 4 else 1,
        norm_eps=norm_eps,
        rotary_mode=2,
        enable_grad=False,
    )
    return compressed_kv


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


_ConfigT = TypeVar("_ConfigT", bound="DeepseekV4Config")


@dataclass
class DeepseekV4Config:
    """DeepSeek-V4 model config (DSV3.2 MLA fields + DSV4-specific fields)."""

    model_type: str = "deepseek_v4"
    hidden_size: int = 4096
    n_layers: int = 43
    n_heads: int = 64
    head_dim: int = 512
    vocab_size: int = 129280
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 1048576
    original_max_position_embeddings: int = 65536
    rope_scaling_factor: float = 16.0
    rope_beta_fast: int = 32
    rope_beta_slow: int = 1
    q_lora_rank: int = 1024
    qk_rope_head_dim: int = 64
    # DSV4-specific
    o_lora_rank: int = 1024
    o_groups: int = 8
    compress_ratios: list[int] = field(default_factory=list)
    compress_rope_theta: float = 160000.0
    sliding_window: int = 128
    causal: bool = True
    n_activated_experts: int = 6
    n_hash_layers: int = 3
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    scoring_func: str = "sqrtsoftplus"
    index_head_dim: int = 128
    index_n_heads: int = 64
    index_topk: int = 512
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    moe_intermediate_size: int = 2048
    swiglu_limit: float = 10.0
    first_k_dense_replace: int = 0
    moe_layer_freq: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    tp_size: int = 1
    tp_rank: int = 0
    moe_tp_size: int = 1
    moe_tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    cp_size: int = 1
    cp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    layers_to_capture: tuple[int, ...] = ()
    dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_dict(cls: type[_ConfigT], d: dict[str, Any], parallel_config: dict[str, Any]) -> _ConfigT:
        cp_size = int(parallel_config.get("cp_size", 1))
        cp_rank = int(parallel_config.get("cp_rank", 0))
        if cp_size > 1 and not 0 <= cp_rank < cp_size:
            raise ValueError(f"DeepSeek-V4 CP rank {cp_rank} is outside [0, {cp_size})")
        rs_raw = d.get("rope_scaling")
        rs = rs_raw if isinstance(rs_raw, dict) else {}

        def rope_value(
            model_arg: str,
            nested_key: str,
            default: float | int,
            *legacy_keys: str,
        ) -> float | int:
            # PyCausalLM reflects ModelArgs into this dict. DSV4 uses factor,
            # beta_fast/beta_slow and rope_scaling_attn_factor directly; older
            # generic aliases may also be present with their zero defaults.
            for key in (model_arg, *legacy_keys):
                value = d.get(key)
                if value not in (None, 0, 0.0):
                    return value
            value = rs.get(nested_key)
            return default if value in (None, 0, 0.0) else value

        n_layers = int(_pick(d, "num_hidden_layers", "n_layers", default=cls.n_layers))
        compress_ratios = [1 if int(ratio) <= 1 else int(ratio) for ratio in d.get("compress_ratios", [])]
        if len(compress_ratios) < n_layers:
            compress_ratios.extend([1] * (n_layers - len(compress_ratios)))

        tp_size = int(parallel_config.get("tp_size", 1))
        tp_rank = int(parallel_config.get("tp_rank", 0))
        return cls(
            dtype=PyModelBase.resolve_dtype(d),
            model_type=_pick(d, "model_type", default=cls.model_type),
            hidden_size=int(_pick(d, "hidden_size", default=cls.hidden_size)),
            n_layers=n_layers,
            n_heads=int(_pick(d, "n_heads", "num_attention_heads", default=64)),
            head_dim=int(_pick(d, "head_dim", default=512)),
            vocab_size=int(_pick(d, "vocab_size", default=129280)),
            rms_norm_eps=float(_pick(d, "rms_norm_eps", default=cls.rms_norm_eps)),
            rope_theta=float(_pick(d, "rope_theta", default=10000.0)),
            max_position_embeddings=int(_pick(d, "max_position_embeddings", default=1048576)),
            original_max_position_embeddings=int(
                rope_value(
                    "rope_scaling_original_max_position_embeddings",
                    "original_max_position_embeddings",
                    65536,
                )
            ),
            rope_scaling_factor=float(rope_value("factor", "factor", 16.0, "rope_scaling_factor")),
            rope_beta_fast=int(rope_value("beta_fast", "beta_fast", 32, "rope_scaling_beta_fast")),
            rope_beta_slow=int(rope_value("beta_slow", "beta_slow", 1, "rope_scaling_beta_slow")),
            q_lora_rank=int(_pick(d, "q_lora_rank", default=cls.q_lora_rank)),
            qk_rope_head_dim=int(_pick(d, "qk_rope_head_dim", default=64)),
            o_lora_rank=int(_pick(d, "o_lora_rank", default=1024)),
            o_groups=int(_pick(d, "o_groups", default=8)),
            compress_ratios=compress_ratios,
            compress_rope_theta=float(_pick(d, "compress_rope_theta", default=160000.0)),
            sliding_window=d.get("sliding_window", cls.sliding_window),
            causal=_pick(d, "causal", default=cls.causal),
            n_activated_experts=int(_pick(d, "n_activated_experts", "num_experts_per_tok", default=6)),
            # PyCausalLM reflects the native ModelArgs field as n_hash_layers;
            # direct Hugging Face config dictionaries use num_hash_layers.
            n_hash_layers=int(_pick(d, "n_hash_layers", "num_hash_layers", default=3)),
            hc_mult=int(_pick(d, "hc_mult", default=4)),
            hc_sinkhorn_iters=int(_pick(d, "hc_sinkhorn_iters", default=20)),
            hc_eps=float(_pick(d, "hc_eps", default=1e-6)),
            scoring_func=_pick(d, "scoring_func", default="sqrtsoftplus"),
            index_head_dim=int(_pick(d, "index_head_dim", default=128)),
            index_n_heads=int(_pick(d, "index_n_heads", default=cls.index_n_heads)),
            index_topk=int(_pick(d, "index_topk", default=512)),
            n_routed_experts=int(_pick(d, "n_routed_experts", default=cls.n_routed_experts)),
            n_shared_experts=int(_pick(d, "n_shared_experts", default=1)),
            moe_intermediate_size=int(_pick(d, "moe_intermediate_size", default=cls.moe_intermediate_size)),
            swiglu_limit=float(_pick(d, "swiglu_limit", default=10.0)),
            first_k_dense_replace=int(_pick(d, "first_k_dense_replace", default=0)),
            moe_layer_freq=int(_pick(d, "moe_layer_freq", default=1)),
            norm_topk_prob=bool(_pick(d, "norm_topk_prob", default=True)),
            routed_scaling_factor=float(_pick(d, "routed_scaling_factor", default=1.5)),
            tp_size=tp_size,
            tp_rank=tp_rank,
            moe_tp_size=int(parallel_config.get("moe_tp_size", 1)),
            moe_tp_rank=int(parallel_config.get("moe_tp_rank", 0)),
            ep_size=int(parallel_config.get("ep_size", tp_size)),
            ep_rank=int(parallel_config.get("ep_rank", tp_rank)),
            cp_size=cp_size,
            cp_rank=cp_rank,
            dp_size=int(parallel_config.get("dp_size", 1)),
            dp_rank=int(parallel_config.get("dp_rank", 0)),
            layers_to_capture=tuple(int(layer_id) for layer_id in _pick(d, "layers_to_capture", default=[])),
        )

    # -- aliases so DSV3.2-reused modules (MoE/MLP) read DSV4 config unchanged --
    @property
    def intermediate_size(self) -> int:
        return self.moe_intermediate_size


# ---------------------------------------------------------------------------
# DeepSeek-V4 RoPE
# ---------------------------------------------------------------------------


class DeepseekV4RotaryEmbedding(nn.Module):
    """Compact-cache equivalent of C++ DeepseekV4RotaryEmbedding.

    C++ keeps cache length and YaRN's old-context length as separate inputs.
    The generic Python DeepseekYarnRotaryEmbedding derives cache length as
    ``old_context * factor``, which cannot represent the native DSV4 call.
    """

    _cache_lock = threading.Lock()
    _cache_by_descriptor: dict[tuple[Any, ...], torch.Tensor] = {}

    cos_sin_cache: torch.Tensor

    def __init__(
        self,
        rotary_dim: int,
        max_position_embeddings: int,
        scaling_factor: float,
        theta: float,
        beta_fast: int,
        beta_slow: int,
        old_context_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        descriptor = (
            rotary_dim,
            max_position_embeddings,
            scaling_factor,
            theta,
            beta_fast,
            beta_slow,
            old_context_len,
            dtype,
            torch.device(device),
        )
        with self._cache_lock:
            cache = self._cache_by_descriptor.get(descriptor)
            if cache is None:
                # Build in CPU float32 for BF16 rounding parity with the native cache.
                cpu = torch.device("cpu")
                inv_freq = DeepseekYarnRotaryEmbedding._yarn_inv_freq(
                    scaling_factor,
                    rotary_dim,
                    theta,
                    beta_fast,
                    beta_slow,
                    old_context_len,
                    cpu,
                )
                positions = torch.arange(max_position_embeddings, dtype=torch.float32, device=cpu)
                freqs = torch.outer(positions, inv_freq)
                cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(device=device, dtype=dtype).contiguous()
                self._cache_by_descriptor[descriptor] = cache
        self.register_buffer("cos_sin_cache", cache, persistent=False)


# ---------------------------------------------------------------------------
# HyperConnection
# ---------------------------------------------------------------------------


class _DeepseekHyperConnection(nn.Module):
    def __init__(self, cfg: DeepseekV4Config, device: torch.device) -> None:
        super().__init__()
        self.hc_mult = cfg.hc_mult
        self.hc_eps = cfg.hc_eps
        self.norm_eps = cfg.rms_norm_eps
        self.sinkhorn_iters = cfg.hc_sinkhorn_iters
        mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult
        hc_dim = cfg.hc_mult * cfg.hidden_size
        # hc_fn/scale/base per sub-block. C++ registers these as float32.
        for part in ("attn", "ffn"):
            self.register_parameter(
                f"hc_{part}_fn",
                nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32, device=device)),
            )
            self.register_parameter(
                f"hc_{part}_base",
                nn.Parameter(torch.empty(mix_hc, dtype=torch.float32, device=device)),
            )
            self.register_parameter(
                f"hc_{part}_scale",
                nn.Parameter(torch.empty(3, dtype=torch.float32, device=device)),
            )


class DeepseekV4HyperConnection(_DeepseekHyperConnection):
    """HyperConnection residual path (hc_pre + hc_post).

    Faithful port of the C++ ``DeepseekV4DecoderLayerImpl::hc_pre``/``hc_post``
    (deepseek_v4_decoder_layer.cpp:238+), which call the registered NPU
    ``hc_pre``/``hc_post`` kernels. hc_pre mixes the hc_mult parallel residual
    streams into one sub-block input (via Sinkhorn); hc_post combines the
    sub-block output with the residual. Weight shapes match the checkpoint:
    ``hc_fn = [mix_hc, hc_dim]`` where ``mix_hc = (2+hc_mult)*hc_mult`` and
    ``hc_dim = hc_mult*hidden``; ``hc_base = [mix_hc]``; ``hc_scale = [3]``.
    """

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Call the registered hc_pre kernel: x [T, hc_mult, hidden] -> (attn_input, post, comb)."""
        return kernels.hc_pre(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.sinkhorn_iters,
            self.norm_eps,
            self.hc_eps,
        )

    def hc_post(
        self,
        sub_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        """Call the registered hc_post kernel: combine sub-block output + residual.

        Faithful port of C++ (decoder_layer.cpp:258-272): when x=2D, residual=3D,
        post=2D, comb=3D, unsqueeze(0) all inputs (kernel expects 3D/4D/3D/4D),
        then squeeze(0) the output.
        """
        if sub_out.dim() == 2 and residual.dim() == 3 and post.dim() == 2 and comb.dim() == 3:
            out = kernels.hc_post(
                sub_out.unsqueeze(0),
                residual.unsqueeze(0),
                post.unsqueeze(0),
                comb.unsqueeze(0),
            )
            return out.squeeze(0)
        return kernels.hc_post(sub_out, residual, post, comb)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class DeepseekV4Attention(Attention):
    """DeepSeek-V4 DSA attention.

    Projects q/kv (W8A8), applies RoPE, hands q/kv to the DSA backend
    (``backend.execute``), then runs the two-stage o_a/o_b output projection.
    The compressor + indexer are wired through backend callbacks so the
    attention forward stays a thin orchestrator matching the C++ flow.
    """

    def __init__(
        self,
        cfg: DeepseekV4Config,
        layer_id: int,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        tp = cfg.tp_size
        if cfg.o_groups <= 0 or cfg.o_groups % tp != 0:
            message = f"DeepSeek-V4 o_groups {cfg.o_groups} must be positive and divisible by TP size {tp}"
            raise ValueError(message)
        num_heads, num_kv_heads = mla_head_split(cfg.n_heads, tp)
        head_dim = cfg.head_dim
        compress_ratio = cfg.compress_ratios[layer_id]
        if compress_ratio not in (1, 4, 128):
            message = f"unsupported DeepSeek-V4 compression ratio: {compress_ratio}"
            raise ValueError(message)
        super().__init__(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            sliding_window=cfg.sliding_window,
            layer_id=layer_id,
            causal=cfg.causal,
        )
        self.compress_ratio = compress_ratio
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.nope_head_dim = head_dim - cfg.qk_rope_head_dim
        # Attention sink (learnable logit bias per head), loaded from
        # ``attn_sink`` in the checkpoint. Registered as float32 (the
        # sparse_attn_sharedkv kernel requires DT_FLOAT sinks).
        self.register_parameter(
            "attn_sink",
            nn.Parameter(torch.empty(num_heads, dtype=torch.float32, device=device)),
        )
        self.attn_sink_loaded = False
        # q/kv down-projections (W8A8).
        # Native DSV4 keeps dynamic-W8A8 weights in checkpoint [N, K] layout
        # and calls quant_matmul with transpose2=true.
        self.q_a_proj = W8A8DynamicLinear(
            cfg.hidden_size,
            cfg.q_lora_rank,
            device,
            transpose_weight_after_loading=False,
        )
        self.kv_proj = W8A8DynamicLinear(
            cfg.hidden_size,
            head_dim,
            device,
            transpose_weight_after_loading=False,
        )
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.kv_a_layernorm = RMSNorm(head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        # q up-projection (W8A8) produces [T, num_heads, head_dim].
        self.q_b_proj = W8A8DynamicLinear(
            cfg.q_lora_rank,
            num_heads * head_dim,
            device,
            transpose_weight_after_loading=False,
        )
        self.register_buffer(
            "q_rms_gamma",
            torch.ones(head_dim, dtype=dtype, device=device),
        )
        # Two-stage output projection: o_a (column) -> grouped low-rank -> o_b (row).
        # o_a input is the per-group head slice = global_num_heads * head_dim / o_groups
        # (uses the GLOBAL head count, not the TP-local one); C++ matches this.
        self.n_local_groups = cfg.o_groups // tp
        self.o_lora_rank = cfg.o_lora_rank
        o_a_in = (cfg.n_heads * head_dim) // cfg.o_groups
        # ColumnParallelLinear takes out_features_PER_PARTITION, so shard the
        # full o_groups*o_lora output by tp (matches the C++ ColumnParallelLinear
        # which hands the per-partition count).
        self.o_a_proj = ColumnParallelLinear(
            o_a_in,
            (cfg.o_groups * cfg.o_lora_rank) // tp,
            tp,
            dtype=dtype,
            device=device,
        )
        # Native RowParallelLinear keeps the checkpoint [N, K] layout and calls
        # F.linear(input, weight). Do not transpose o_b to FRACTAL_NZ here:
        # that changes the NPU matmul accumulation order for BF16.
        self.o_b_proj = RowParallelLinear(
            (cfg.o_groups * cfg.o_lora_rank) // tp,
            cfg.hidden_size,
            tp,
            dtype=dtype,
            device=device,
            use_checkpoint_layout=True,
        )
        self.indexer: DeepseekV4Indexer | None = (
            DeepseekV4Indexer(cfg, self.layer_id, device) if compress_ratio == 4 and cfg.index_topk > 0 else None
        )
        # Cmp_kv compressor (separate from the indexer compressor). C++ DSA
        # attention has its own CompressorImpl with head_dim_=512 (attention
        # head_dim), distinct from the indexer's head_dim_=128. Weights loaded
        # from attn.compressor.* (not attn.indexer.compressor.*).
        # wkv/wgate out = coff * head_dim (coff=2 for C4, 1 for C128);
        # norm=head_dim; ape=[4, coff*head_dim].
        if compress_ratio > 1:
            cmp_coff = 2 if compress_ratio == 4 else 1
            cmp_out = cmp_coff * head_dim
            self.cmp_wkv = nn.Linear(
                cfg.hidden_size,
                cmp_out,
                bias=False,
                dtype=torch.float32,
                device=device,
            )
            self.cmp_wgate = nn.Linear(
                cfg.hidden_size,
                cmp_out,
                bias=False,
                dtype=torch.float32,
                device=device,
            )
            self.cmp_ape = nn.Parameter(torch.empty(compress_ratio, cmp_out, dtype=torch.float32, device=device))
            self.cmp_norm = RMSNorm(head_dim, cfg.rms_norm_eps, dtype=torch.float32, device=device)
            # The compressor kernel consumes these weights as BF16. Keep the
            # checkpoint-facing FP32 parameters and cache one converted copy
            # after loading instead of allocating one on every forward.
            self.register_buffer("_cmp_wkv_bf16", None, persistent=False)
            self.register_buffer("_cmp_wgate_bf16", None, persistent=False)
            self.register_buffer("_cmp_norm_bf16", None, persistent=False)

    def process_weights_after_loading(self) -> None:
        for m in (self.q_a_proj, self.kv_proj, self.q_b_proj):
            m.process_weights_after_loading()
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()
        if self.compress_ratio > 1:
            self._cmp_wkv_bf16 = self.cmp_wkv.weight.to(torch.bfloat16).contiguous()
            self._cmp_wgate_bf16 = self.cmp_wgate.weight.to(torch.bfloat16).contiguous()
            self._cmp_norm_bf16 = self.cmp_norm.weight.to(torch.bfloat16).contiguous()

    def project_kv(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        pertoken_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        projected = (
            self.kv_proj(hidden) if pertoken_scale is None else self.kv_proj.forward_quantized(hidden, pertoken_scale)
        )
        kv = self.kv_a_layernorm(projected).view(-1, 1, self.head_dim)
        kernels.npu_inplace_partial_rotary_mul(kv, cos, sin, self.nope_head_dim)
        return kv

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Project hidden states and run compressed attention with the batch RoPE."""
        num_tokens = hidden.shape[0]
        context = get_forward_context()
        backend = cast("DsaAttentionBackend", context.attention_backend)
        dsa = cast("DsaMetadata", context.metadata.dsa_metadata)
        cp_ctx = dsa.v4_cp_context
        kv_hidden = cp_ctx.gather_restore(hidden) if cp_ctx is not None else hidden

        hidden_int8, hidden_scale = kernels.dynamic_quant(hidden)
        q_a = self.q_a_proj.forward_quantized(hidden_int8, hidden_scale)
        qr, qr_pertoken_scale = rms_norm_dynamic_quant(q_a, self.q_a_layernorm.weight, self.q_a_layernorm.eps)
        q = self.q_b_proj.forward_quantized(qr, qr_pertoken_scale).view(num_tokens, self.num_heads, self.head_dim)
        q = cast("torch.Tensor", kernels.rms_norm(q, self.q_rms_gamma, self.q_a_layernorm.eps))

        ratio = self.compress_ratio
        cos, sin = dsa.input_rope_by_ratio[ratio]
        kernels.npu_inplace_partial_rotary_mul(q, cos, sin, self.nope_head_dim)

        if cp_ctx is None:
            kv_tensor = self.project_kv(hidden_int8, cos, sin, pertoken_scale=hidden_scale)
        else:
            kv_cos, kv_sin = cp_ctx.global_rope_by_ratio[ratio]
            kv_tensor = self.project_kv(kv_hidden, kv_cos, kv_sin)

        attn_out = backend.execute(
            q,
            kv_tensor,
            kv_tensor,
            self,
            compressor=partial(self._run_compressor, kv_hidden) if ratio > 1 else None,
            indexer=partial(self.indexer.select_qli_dsv4, qr, qr_pertoken_scale, hidden, kv_hidden)
            if self.indexer is not None
            else None,
        )
        # Native DSA rotates the attention output back before o_a/o_b.
        kernels.npu_inplace_partial_rotary_mul(
            attn_out,
            cos,
            dsa.inverse_input_sin_by_ratio[ratio],
            self.nope_head_dim,
        )
        out = attn_out.view(num_tokens, self.n_local_groups, -1)
        # Match C++ DSAttentionImpl exactly. A flattened F.linear is
        # mathematically equivalent but selects a different NPU accumulation
        # path and produces layer-by-layer BF16 drift.
        wo_a = self.o_a_proj.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o_low = torch.einsum("tgd,grd->tgr", out, wo_a)
        projected: torch.Tensor = self.o_b_proj(o_low.reshape(num_tokens, -1))
        return projected

    def _run_compressor(
        self,
        hidden: torch.Tensor,
        layer_cache: LayerCache,
        dsa: DsaMetadata,
        mapping: _CompressedAttentionCacheMapping,
    ) -> torch.Tensor | None:
        return _compress_kv(
            hidden,
            kv_state=layer_cache.compress_kv_state,
            score_state=layer_cache.compress_score_state,
            dsa=dsa,
            layer_id=self.layer_id,
            kv_cache_idx=mapping.kv_state_cache_idx,
            score_cache_idx=mapping.score_state_cache_idx,
            wkv=self._cmp_wkv_bf16,
            wgate=self._cmp_wgate_bf16,
            ape=self.cmp_ape,
            norm_weight=self._cmp_norm_bf16,
            norm_eps=self.cmp_norm.eps,
        )


class DeepseekV4Indexer(nn.Module):
    """DeepSeek-V4 indexer: Hadamard rotation + compressor + quant lightning.

    Faithful to the C++ ``DeepseekV4IndexerImpl`` (deepseek_v4_indexer.cpp):
    Hadamard-rotates the compressed key, runs the NSA compressor, scatters the
    compressed key into the paged index cache, then runs the quantized lightning
    indexer to pick top-k compressed blocks.
    """

    hadamard: torch.Tensor

    def __init__(self, cfg: DeepseekV4Config, layer_id: int, device: torch.device) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.layer_id = layer_id
        self.n_head = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        self.topk = cfg.index_topk
        self.hadamard_scale = self.head_dim**-0.5
        self.softmax_scale = self.hadamard_scale * self.n_head**-0.5
        padded_dim = 1 << (self.head_dim - 1).bit_length()
        self.register_buffer("hadamard", create_hadamard_matrix(padded_dim, torch.bfloat16, device), persistent=False)
        # indexer q projection + scoring weights + compressor (K projection is
        # done by the compressor's wkv, so there is no separate wk/k_norm --
        # matches C++ DeepseekV4IndexerImpl).
        self.wq_b = W8A8DynamicLinear(
            cfg.q_lora_rank,
            self.n_head * self.head_dim,
            device,
            transpose_weight_after_loading=False,
        )
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_head, bias=False, dtype=dtype, device=device)
        # Compressor: wkv (fused wk+wv, unquantized f32) + wgate + ape + norm.
        # wkv out = 2*head_dim (cat of wk, wv); ape = [4, 2*head_dim].
        cmp_out = 2 * self.head_dim
        self.compressor_wkv = nn.Linear(cfg.hidden_size, cmp_out, bias=False, dtype=torch.float32, device=device)
        self.compressor_wgate = nn.Linear(cfg.hidden_size, cmp_out, bias=False, dtype=torch.float32, device=device)
        self.compressor_ape = nn.Parameter(torch.empty(4, cmp_out, dtype=torch.float32, device=device))
        self.compressor_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=torch.float32, device=device)
        # Keep the checkpoint-facing FP32 parameters while reusing the BF16
        # tensors required by the compressor kernel across forwards.
        self.register_buffer("_compressor_wkv_bf16", None, persistent=False)
        self.register_buffer("_compressor_wgate_bf16", None, persistent=False)
        self.register_buffer("_compressor_norm_bf16", None, persistent=False)

    def process_weights_after_loading(self) -> None:
        self.wq_b.process_weights_after_loading()
        self._compressor_wkv_bf16 = self.compressor_wkv.weight.to(torch.bfloat16).contiguous()
        self._compressor_wgate_bf16 = self.compressor_wgate.weight.to(torch.bfloat16).contiguous()
        self._compressor_norm_bf16 = self.compressor_norm.weight.to(torch.bfloat16).contiguous()

    def select_qli_dsv4(
        self,
        qr: torch.Tensor,
        qr_pertoken_scale: torch.Tensor,
        hidden: torch.Tensor,
        kv_hidden: torch.Tensor,
        layer_cache: LayerCache,
        dsa: DsaMetadata,
        mapping: _CompressedAttentionCacheMapping,
    ) -> torch.Tensor:
        index_cache = layer_cache.index
        if index_cache is None:
            return torch.empty(0, dtype=torch.int32)
        key_dequant_scale = cast("torch.Tensor", layer_cache.indexer_scale)
        device = index_cache.device
        block_table = _get_layer_cache_tensor(dsa.block_tables, self.layer_id, mapping.index_cache_idx)
        query_seq_lens = dsa.actual_seq_lengths_query
        if query_seq_lens.numel() > 1:
            query_seq_lens = query_seq_lens[1:]
        key_seq_lens = dsa.actual_seq_lengths_kv
        qli_metadata = dsa.qli_metadata
        for name, tensor in (
            ("query_seq_lens", query_seq_lens),
            ("key_seq_lens", key_seq_lens),
            ("block_table", block_table),
            ("qli_metadata", qli_metadata),
        ):
            if tensor is None or tensor.numel() == 0:
                message = f"QLI {name} must be defined and non-empty"
                raise RuntimeError(message)
            if tensor.device != device:
                message = f"QLI {name} must be on {device}, got {tensor.device}"
                raise RuntimeError(message)

        q_idx = self.wq_b.forward_quantized(qr, qr_pertoken_scale).view(-1, self.n_head, self.head_dim)
        if self.rope_dim > 0:
            cos, sin = dsa.input_rope_by_ratio[4]
            rope_start_dim = max(self.head_dim - self.rope_dim, 0)
            kernels.npu_inplace_partial_rotary_mul(q_idx, cos.to(q_idx.dtype), sin.to(q_idx.dtype), rope_start_dim)
        q_idx = self._rotate_hadamard(q_idx)
        weights = self.weights_proj(hidden) * self.softmax_scale
        kv = _compress_kv(
            kv_hidden,
            kv_state=layer_cache.compress_index_kv_state,
            score_state=layer_cache.compress_index_score_state,
            dsa=dsa,
            layer_id=self.layer_id,
            kv_cache_idx=mapping.index_kv_state_cache_idx,
            score_cache_idx=mapping.index_score_state_cache_idx,
            wkv=self._compressor_wkv_bf16,
            wgate=self._compressor_wgate_bf16,
            ape=self.compressor_ape,
            norm_weight=self._compressor_norm_bf16,
            norm_eps=self.compressor_norm.eps,
        )
        if kv is not None and kv.numel() > 0:
            slot = _get_layer_cache_tensor(dsa.slot_mappings, self.layer_id, mapping.index_cache_idx)
            if slot is not None and slot.numel() > 0:
                kv_quant, kv_scale = kernels.dynamic_quant(self._rotate_hadamard(kv))
                scatter_by_slot(index_cache, slot, kv_quant)
                scatter_by_slot(key_dequant_scale, slot, kv_scale.unsqueeze(-1))
        q_quant, q_scale = kernels.dynamic_quant(q_idx)
        q_scale = q_scale.to(torch.float16)
        topk: torch.Tensor = kernels.quant_lightning_indexer(
            q_quant,
            index_cache,
            weights.to(torch.float16),
            q_scale,
            key_dequant_scale,
            qli_metadata,
            query_seq_lens,
            key_seq_lens,
            block_table,
            self.topk,
            cmp_ratio=4,
        )
        return topk

    def _rotate_hadamard(self, x: torch.Tensor) -> torch.Tensor:
        hadamard = self.hadamard
        dim = x.size(-1)
        x2d = x.reshape(-1, dim)
        dim_padded = hadamard.size(0)
        if dim != dim_padded:
            x2d = torch.nn.functional.pad(x2d, (0, dim_padded - dim))
        out = torch.nn.functional.linear(x2d, hadamard)[:, :dim].reshape(x.shape)
        return out * self.hadamard_scale if self.hadamard_scale != 1.0 else out


# ---------------------------------------------------------------------------
# DSV4 MoE with hash routing
# ---------------------------------------------------------------------------


def _dispatch_ffn_combine_row_limit(hidden_size: int, topk: int) -> int:
    """Maximum W8A8 rows per EP source admitted by the A3 tiler and its HCCL window."""
    configured = os.environ.get("HCCL_BUFFSIZE")
    mib = 1024 * 1024
    # xLLM creates a 512 MiB communicator by default. The kernel's host
    # tiler independently defaults to 200 MiB and reads a uint16 MiB value.
    comm_mib = int(configured) if configured else 512
    tiling_mib = comm_mib if configured and comm_mib <= 65535 else 200
    row_bytes = topk * hidden_size
    window = comm_mib * mib
    dispatch_bytes = ((window // 3 + 511) // 512) * 512
    limit = min(
        (tiling_mib - 10) * mib // (3 * row_bytes),
        dispatch_bytes // row_bytes,
        (window - dispatch_bytes - 3 * mib) // (2 * row_bytes),
        mib // (topk * 4),
    )
    if limit <= 0:
        raise ValueError("The HCCL window cannot fit one DispatchFFNCombine input row")
    return limit


class DeepseekV4MoE(nn.Module):
    """DeepSeek-V4 MoE with hash routing.

    Uses ``moe_gating_top_k_hash`` for routing (hash layers) or bias-based
    routing (non-hash layers), then ``grouped_moe_with_selected_experts`` for
    expert computation, plus shared experts. Mirrors C++ DeepseekV4GateImpl +
    FusedMoEImpl::forward_with_selected_experts.
    """

    def __init__(
        self,
        cfg: DeepseekV4Config,
        layer_id: int,
        device: torch.device,
        *,
        fuse_shared_expert_activation: bool = False,
        fused_mc2_group: str = "",
        pretranspose_w8a8_weights: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.fuse_shared_expert_activation = fuse_shared_expert_activation
        self.pretranspose_w8a8_weights = pretranspose_w8a8_weights
        dtype = cfg.dtype
        self._use_router_norm_cast = (
            cfg.model_type == "deepseek_v41"
            and device.type in ("npu", "privateuseone")
            and dtype == torch.bfloat16
            and torch.npu.get_device_name(device).startswith("Ascend910_93")
            and has_rms_norm_cast()
        )
        self.topk = cfg.n_activated_experts
        self.num_total_experts = cfg.n_routed_experts
        self.routed_scaling = cfg.routed_scaling_factor
        self.gate_norm_type = {"softmax": 0, "sigmoid": 1}.get(cfg.scoring_func, 2)
        # EP: each rank holds num_experts_per_rank experts (not all).
        # Mirrors C++ FusedMoEImpl (fused_moe.cpp:420-421).
        self.ep_size = cfg.ep_size if cfg.ep_size > 0 else cfg.tp_size
        ep_rank = cfg.ep_rank if cfg.ep_size > 0 else cfg.tp_rank
        # Attention TP and MoE TP are independent under orthogonal CP. C++
        # exposes both process groups; deriving MoE TP from attention TP makes
        # cp=2, ep=8 fail at construction time (attention TP=4, MoE TP=1).
        self.moe_tp_size, self.moe_tp_rank = cfg.moe_tp_size, cfg.moe_tp_rank
        self.dp_size = cfg.dp_size
        self.dp_rank = cfg.dp_rank
        self.num_experts_per_rank, remainder = divmod(self.num_total_experts, self.ep_size)
        if remainder:
            raise ValueError(f"n_routed_experts {self.num_total_experts} not divisible by EP size {self.ep_size}")
        self.start_expert_id = ep_rank * self.num_experts_per_rank
        # DSV4 Flash checkpoints use W4A8_DYNAMIC routed experts.  The packed
        # storage shape is discovered from the checkpoint in load_weights;
        # keep expert tensors empty until then to avoid allocating the W8A8
        # fallback shape for all 43 layers.
        self.w4a8_dynamic = False
        # Gate weight [n_total_experts, hidden] float32 (replicated, not sharded).
        self.gate = nn.Linear(cfg.hidden_size, cfg.n_routed_experts, bias=False, dtype=torch.float32, device=device)
        self.tid2eid: nn.Parameter | None = None
        self.e_score_correction_bias: nn.Parameter | None = None
        if 0 <= layer_id < cfg.n_hash_layers:
            self.tid2eid = nn.Parameter(
                torch.empty(
                    cfg.vocab_size,
                    cfg.n_activated_experts,
                    dtype=torch.int32,
                    device=device,
                ),
                requires_grad=False,
            )
        else:
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(
                    cfg.n_routed_experts,
                    dtype=torch.float32,
                    device=device,
                ),
                requires_grad=False,
            )

        self._fused_mc2_group = (
            fused_mc2_group
            if fused_mc2_group
            and device.type == "npu"
            and dtype == torch.bfloat16
            and self.moe_tp_size == 1
            and self.ep_size > 1
            and self.ep_size == cfg.dp_size * cfg.tp_size
            and self.tid2eid is None
            and torch.npu.get_device_name(device).startswith("Ascend910_93")
            else ""
        )
        self.mc2_dispatch_row_limit: int | None = None
        self._dispatch_scales: tuple[torch.Tensor, torch.Tensor] | None = None

        self.gate_bias_vl = None
        if getattr(cfg, "enable_vision", False) and self.e_score_correction_bias is not None:
            self.image_token_id = cfg.image_token_id
            self.gate_bias_vl = nn.Parameter(torch.empty_like(self.e_score_correction_bias), requires_grad=False)

        # Expert weights — EP sharded: each rank holds num_experts_per_rank experts
        # (not all n_routed_experts). Mirrors C++ FusedMoEImpl (fused_moe.cpp:605-624).
        self.experts_w13 = nn.Parameter(torch.empty(0, dtype=torch.int8, device=device), requires_grad=False)
        self.experts_w2 = nn.Parameter(torch.empty(0, dtype=torch.int8, device=device), requires_grad=False)
        self.register_buffer("experts_w13_scale", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w13_scale_second", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer(
            "experts_w2_scale",
            torch.empty(0, dtype=torch.bfloat16 if dtype == torch.bfloat16 else torch.float32, device=device),
        )
        self.register_buffer("experts_w2_scale_second", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w13_scale_bias", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w2_scale_bias", torch.empty(0, dtype=torch.float32, device=device))

        self.shared_experts = DeepseekV3MLP(cfg, device, expert_shard=(self.moe_tp_size, self.moe_tp_rank))
        # C++ applies this optional gate only when its checkpoint weight is
        # present. Keep the module registered so the parameter ownership and
        # forward structure match FusedMoEImpl without changing ungated
        # checkpoints.
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype, device=device)
        self.shared_expert_gate_is_loaded = False

    def process_weights_after_loading(self) -> None:
        self._dispatch_scales = None
        self.mc2_dispatch_row_limit = None
        if self.w4a8_dynamic:
            # Match FusedMoEImpl::preprocess_w4a8_dynamic_weights.  Ascend
            # stores each W4 output pair in one int8 row; after transpose the
            # operator consumes NZ/INT32 packed weights and int64 bit-cast
            # per-channel scales plus the summed scale_bias.
            def _pack(weight: torch.Tensor) -> torch.Tensor:
                weight = pack_fractal_nz(weight.transpose(1, 2).contiguous())
                return weight.view(torch.int32).contiguous()

            self.experts_w13.data = _pack(self.experts_w13)
            self.experts_w2.data = _pack(self.experts_w2)
            if self.experts_w13.device.type == "npu":
                torch.npu.synchronize(self.experts_w13.device)
            self._prepare_w4a8_scales()
        else:
            if not self.pretranspose_w8a8_weights:
                # W8A8 grouped path: [expert, out, in] -> [expert, in, out].
                w13 = self.experts_w13.data.transpose(1, 2)
                w2 = self.experts_w2.data.transpose(1, 2)
                if w13.device.type == "npu":
                    w13, w2 = kernels.prepare_grouped_moe_weights(w13, w2)
                else:
                    w13, w2 = w13.contiguous(), w2.contiguous()
                self.experts_w13.data = w13
                self.experts_w2.data = w2
            self.experts_w13_scale.data = self.experts_w13_scale.data.squeeze(-1).contiguous()
            scale_dtype = torch.bfloat16 if self.shared_expert_gate.weight.dtype == torch.bfloat16 else torch.float32
            self.experts_w2_scale.data = self.experts_w2_scale.data.squeeze(-1).to(scale_dtype).contiguous()
            if self._fused_mc2_group:
                self._prepare_fused_mc2()
        self.shared_experts.process_weights_after_loading()

    @staticmethod
    def _pack_dequant_scale(scale: torch.Tensor) -> torch.Tensor:
        # Bit-cast the FP32 payload into zero-extended INT64 slots on the host.
        bits = scale.float().contiguous().cpu().view(torch.int32).to(torch.int64)
        return (bits & 0xFFFFFFFF).to(scale.device)

    def _prepare_w4a8_scales(self) -> None:
        for scale, second, bias in (
            (self.experts_w13_scale, self.experts_w13_scale_second, self.experts_w13_scale_bias),
            (self.experts_w2_scale, self.experts_w2_scale_second, self.experts_w2_scale_bias),
        ):
            transposed = scale.transpose(1, 2).contiguous()
            if second.numel() > 0:
                groups = second.transpose(1, 2).reshape(transposed.size(0), -1, transposed.size(2))
                # Match the intermediate FP16 rounding in the native loader.
                transposed = (transposed.float() * groups.float()).to(torch.float16)
            scale.data = self._pack_dequant_scale(transposed)
            bias.data = bias.transpose(1, 2).contiguous().sum(1)

    def _prepare_fused_mc2(self) -> None:
        if not has_dispatch_ffn_combine():
            raise RuntimeError("Fused MC2 requires the DispatchFFNCombine NPU operator")
        self.mc2_dispatch_row_limit = _dispatch_ffn_combine_row_limit(self.cfg.hidden_size, self.topk)
        # GroupedMatmul and DispatchFFNCombine consume the same logical weight
        # layout in NZ format. Keep only one expert bank for prefill and decode.
        torch.npu.config.allow_internal_format = True
        self.experts_w13.data = torch_npu.npu_format_cast(self.experts_w13, torch_npu.Format.FRACTAL_NZ)
        self.experts_w2.data = torch_npu.npu_format_cast(self.experts_w2, torch_npu.Format.FRACTAL_NZ)
        self._dispatch_scales = (
            self.experts_w13_scale.float().cpu().view(torch.int32).to(torch.int64).to(self.experts_w13.device),
            self.experts_w2_scale.float().cpu().view(torch.int32).to(torch.int64).to(self.experts_w2.device),
        )

    def _forward_fused_mc2(
        self,
        hidden: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor],
        input_norm: nn.Module | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx = get_forward_context()
        graph = in_acl_graph()
        key = ("v41_mc2", hidden.shape[0])
        if key not in ctx.layer_shared_cache:
            layout = TokenParallelLayout.from_dp(
                hidden.shape[0],
                self.cfg.tp_size,
                self.cfg.tp_rank,
                self.dp_size,
                self.dp_rank,
                ctx.metadata.dp_execution_token_counts,
            )
            valid = layout.valid_tokens
            if not graph and self.dp_size > 1:
                raw = ctx.metadata.raw_dp_execution_token_counts[self.dp_rank]
                valid = max(0, min(valid, raw - self.cfg.tp_rank * layout.shard_tokens))
            active_mask = torch.arange(layout.dispatch_tokens, device=hidden.device) < valid
            ctx.layer_shared_cache[key] = (layout, active_mask)
        else:
            layout, active_mask = ctx.layer_shared_cache[key]
        local = layout.shard(hidden)
        if input_norm is not None and self._use_router_norm_cast:
            local, router_input = rms_norm_cast(local, input_norm.weight, input_norm.eps)
        else:
            local = input_norm(local) if input_norm is not None else local
            router_input = local
        auxiliary = None
        if local.device.type in ("npu", "privateuseone"):
            current = torch.npu.current_stream(local.device)
            auxiliary = shared_expert_stream(local.device)
            auxiliary.wait_stream(current)
            local.record_stream(auxiliary)
            with torch.npu.stream(auxiliary):
                shared = self._shared_output(local)
        gate_ids = None
        if self.gate_bias_vl is not None and input_ids is not None and not graph:
            gate_ids = layout.shard(input_ids.reshape(-1))
        topk_weights, topk_idx = self._route_tokens(router_input, gate_ids)
        # Every source uses the same EP dispatch capacity. Drop dispatch padding
        # before gathering the local attention-TP result.
        dispatch_input = layout.pad_dispatch(local)
        expert_ids = layout.pad_dispatch(topk_idx.to(torch.int32))
        expert_weights = layout.pad_dispatch(topk_weights.float())
        tile_rows = layout.dispatch_tokens
        input_rows = layout.dispatch_tokens * self.cfg.ep_size
        if not graph:
            assert self.mc2_dispatch_row_limit is not None
            tile_rows = min(tile_rows, self.mc2_dispatch_row_limit)
            input_rows = sum(ctx.metadata.dp_execution_token_counts) if self.dp_size > 1 else hidden.size(0)
        if tile_rows == layout.dispatch_tokens:
            routed = self._dispatch_experts(dispatch_input, expert_ids, expert_weights, active_mask, scales, input_rows)
        else:
            # Padding gives every EP rank the same dispatch tiles, including empty DP ranks.
            routed = torch.cat(
                [
                    self._dispatch_experts(x, ids, weights, mask, scales, input_rows)
                    for x, ids, weights, mask in zip(
                        dispatch_input.split(tile_rows),
                        expert_ids.split(tile_rows),
                        expert_weights.split(tile_rows),
                        active_mask.split(tile_rows),
                        strict=True,
                    )
                ]
            )
        if auxiliary is None:
            shared = self._shared_output(local)
        else:
            current.wait_stream(auxiliary)
            shared.record_stream(current)
        return layout.gather(routed[: layout.shard_tokens] + shared, use_decode_tp=True)

    def _dispatch_experts(
        self,
        dispatch_input: torch.Tensor,
        expert_ids: torch.Tensor,
        expert_weights: torch.Tensor,
        active_mask: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor],
        input_rows: int,
    ) -> torch.Tensor:
        return dispatch_ffn_combine(
            dispatch_input,
            self.experts_w13,
            self.experts_w2,
            expert_ids,
            scales[0],
            scales[1],
            expert_weights,
            active_mask,
            self._fused_mc2_group,
            min(input_rows, dispatch_input.size(0) * self.cfg.ep_size) * self.topk,
            self.cfg.swiglu_limit,
            self.cfg.ep_size,
        )

    def _is_fused_mc2_prefill(self) -> bool:
        if self.cfg.model_type != "deepseek_v41" or self.tid2eid is not None:
            return False
        metadata = get_forward_context().metadata
        if self.dp_size == 1:
            return metadata.is_prefill or metadata.is_chunked_prefill
        # The EP group must make the same choice even if a local DP rank has no prefill rows.
        return any(
            rows > 0 and not decode
            for rows, decode in zip(metadata.raw_dp_execution_token_counts, metadata.dp_is_decode, strict=True)
        )

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        *,
        input_norm: nn.Module | None = None,
    ) -> torch.Tensor:
        if self._dispatch_scales is not None and (in_acl_graph() or self._is_fused_mc2_prefill()):
            return self._forward_fused_mc2(hidden, self._dispatch_scales, input_norm, input_ids)
        if input_norm is not None:
            hidden = input_norm(hidden)
        local_tokens = hidden.shape[0]
        if self.tid2eid is None and (self.gate_bias_vl is None or in_acl_graph()):
            input_ids = None
        elif input_ids is None or input_ids.numel() == 0 or local_tokens % input_ids.numel() != 0:
            raise RuntimeError("DeepSeek-V4 hash gate requires input_ids for routing")

        hidden, scatter_state = dp_gather_tokens(hidden, self.dp_size, self.dp_rank)
        if input_ids is not None:
            input_ids = input_ids.reshape(-1).to(hidden.device)
            repeats = local_tokens // input_ids.numel()
            if repeats != 1:
                input_ids = input_ids.repeat_interleave(repeats)
            input_ids, _ = dp_gather_tokens(input_ids, self.dp_size, self.dp_rank)

        topk_weights, topk_idx = self._route_tokens(hidden, input_ids)

        if self.w4a8_dynamic:
            local_mask = (topk_idx >= self.start_expert_id) & (
                topk_idx < self.start_expert_id + self.num_experts_per_rank
            )
            topk_weights = topk_weights * local_mask.to(topk_weights.dtype)
            # W4A8_DYNAMIC uses the same two grouped GEMMs as C++
            # forward_expert: W4 GMM1 -> SwiGLU -> dynamic int8 -> W4 GMM2.
            sorted_hidden, expanded_row_idx, group_list, _ = moe_init_routing_v2(
                hidden,
                topk_idx.to(torch.int32),
                scale=None,
                expert_num=self.num_total_experts,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[self.start_expert_id, self.start_expert_id + self.num_experts_per_rank],
                # Keep expanded activations in model dtype; C++ W4A8 path
                # performs dynamic quantization explicitly after dispatch.
                quant_mode=-1,
            )
            sorted_hidden_i8, input_scale = kernels.dynamic_quant(sorted_hidden)
            group_list = group_list[: self.num_experts_per_rank].to(torch.int64)
            gemm1 = grouped_matmul(
                x=[sorted_hidden_i8],
                weight=[self.experts_w13],
                bias=[self.experts_w13_scale_bias],
                scale=[self.experts_w13_scale],
                per_token_scale=[input_scale],
                split_item=2,
                group_type=0,
                group_list_type=1,
                group_list=group_list,
                output_dtype=torch.bfloat16,
            )[0]
            gate, up = gemm1.chunk(2, dim=-1)
            gate = gate.float()
            up = up.float()
            limit = self.cfg.swiglu_limit
            if 0.0 < limit < 1_000_000.0:
                gate = gate.clamp_max(limit)
                up = up.clamp(min=-limit, max=limit)
            silu = F.silu if in_acl_graph() else torch_npu.npu_silu
            act_i8, act_scale = kernels.dynamic_quant((silu(gate) * up).to(torch.bfloat16))
            gemm2: torch.Tensor = grouped_matmul(
                x=[act_i8],
                weight=[self.experts_w2],
                bias=[self.experts_w2_scale_bias],
                scale=[self.experts_w2_scale],
                per_token_scale=[act_scale],
                split_item=2,
                group_type=0,
                group_list_type=1,
                group_list=group_list,
                output_dtype=hidden.dtype,
            )[0]
            routed_out: torch.Tensor = moe_token_unpermute(
                permuted_tokens=gemm2,
                sorted_indices=expanded_row_idx.abs(),
                probs=topk_weights.to(gemm2.dtype),
            )
        else:
            routed_out = kernels.grouped_moe_with_selected_experts(
                hidden,
                topk_weights,
                topk_idx.to(torch.int32),
                self.experts_w13,
                self.experts_w2,
                self.experts_w13_scale,
                self.experts_w2_scale,
                num_total_experts=self.num_total_experts,
                start_expert_id=self.start_expert_id,
                swiglu_limit=self.cfg.swiglu_limit,
                fuse_input_quantization=True,
            )
        # 4) Shared experts + C++-ordered TP/EP reductions.
        output = self._reduce_moe_outputs(routed_out, self._shared_output(hidden))
        return scatter_state.scatter(output)

    def _route_tokens(self, hidden: torch.Tensor, input_ids: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.gate(hidden.to(torch.float32))
        weights, indices = self._route_with_bias(
            logits, self.e_score_correction_bias, input_ids if self.tid2eid is not None else None
        )
        if self.gate_bias_vl is None or input_ids is None:
            return weights, indices
        # The fused gate takes one expert bias per call. Keep the unbiased
        # weights and expert IDs together when selecting image rows.
        image_weights, image_indices = self._route_with_bias(logits, self.gate_bias_vl, None)
        image = (input_ids == self.image_token_id).view(-1, 1)
        return torch.where(image, image_weights, weights), torch.where(image, image_indices, indices)

    def _route_with_bias(
        self, logits: torch.Tensor, bias: torch.Tensor | None, input_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_weights, topk_idx, _ = moe_gating_top_k_hash(
            x=logits,
            k=self.topk,
            bias=bias,
            input_ids=input_ids,
            tid2eid=self.tid2eid,
            k_group=1,
            group_count=1,
            routed_scaling_factor=self.routed_scaling,
            eps=1e-20,
            group_select_mode=1,
            renorm=int(self.gate_norm_type != 2),
            norm_type=self.gate_norm_type,
            out_flag=False,
        )
        return topk_weights, topk_idx

    def _shared_output(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.fuse_shared_expert_activation:
            # Requantize SwiGLU directly from the INT32 gate/up accumulators.
            shared_out = self.shared_experts.forward_dequant_swiglu_quant(hidden, swiglu_limit=self.cfg.swiglu_limit)
        else:
            shared_out = self.shared_experts(hidden)
        if self.shared_expert_gate_is_loaded:
            shared_out = torch.sigmoid(self.shared_expert_gate(hidden)) * shared_out
        return shared_out

    def _reduce_moe_outputs(self, routed_out: torch.Tensor, shared_out: torch.Tensor) -> torch.Tensor:
        """Reduce routed/shared results in the C++ ``FusedMoEImpl`` order.

        With both MoE TP and EP enabled, routed and shared outputs are partial
        on different dimensions.  C++ reduces each partial over MoE TP first,
        reduces routed over MoE EP, then reduces shared over MoE TP before
        adding the two results (fused_moe.cpp:2158-2181).  Keeping this order
        also keeps every rank in both process groups in the same collective
        sequence.
        """
        ep_size = self.cfg.ep_size if self.cfg.ep_size > 0 else self.cfg.tp_size
        if distributed is None and (ep_size > 1 or self.moe_tp_size > 1):
            raise RuntimeError("Python distributed collectives are unavailable")

        if ep_size > 1:
            if self.moe_tp_size > 1:
                distributed.moe_tp_all_reduce(routed_out)
            distributed.moe_ep_all_reduce(routed_out)
            if self.moe_tp_size > 1:
                distributed.moe_tp_all_reduce(shared_out)
            return routed_out + shared_out

        output = routed_out + shared_out
        if self.moe_tp_size > 1:
            distributed.moe_tp_all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Decoder layer + model
# ---------------------------------------------------------------------------


def _hc_head_merge(
    hidden: torch.Tensor,
    hc_head_fn: torch.Tensor,
    hc_head_base: torch.Tensor,
    hc_head_scale: torch.Tensor,
    cfg: DeepseekV4Config,
) -> torch.Tensor:
    """Merge HyperConnection streams with the shared target/draft algorithm."""
    hidden_float = hidden.to(torch.float32)
    flattened = hidden_float.flatten(-2, -1)
    reciprocal_rms = torch.rsqrt(flattened.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    mixes = torch.matmul(flattened, hc_head_fn.transpose(0, 1))
    weights = torch.sigmoid(mixes * reciprocal_rms * hc_head_scale + hc_head_base)
    weights = weights + cfg.hc_eps
    return (weights.unsqueeze(-1) * hidden_float).sum(-2).to(hidden.dtype)


class DeepseekV4DecoderLayer(nn.Module):
    """DeepSeek-V4 decoder layer: HyperConnection(attn) + HyperConnection(ffn)."""

    def __init__(
        self,
        cfg: DeepseekV4Config,
        layer_id: int,
        device: torch.device,
    ) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.hc = DeepseekV4HyperConnection(cfg, device)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.self_attn = DeepseekV4Attention(cfg, layer_id, device)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        # Dense vs MoE by first_k_dense_replace / moe_layer_freq.
        is_dense = (layer_id < cfg.first_k_dense_replace) or (
            cfg.moe_layer_freq > 1 and layer_id % cfg.moe_layer_freq != 0
        )
        if is_dense:
            self.mlp: DeepseekV3MLP | DeepseekV4MoE = DeepseekV3MLP(cfg, device)
        else:
            self.mlp = DeepseekV4MoE(cfg, layer_id, device)

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Match DeepseekV4DecoderLayerImpl::forward exactly: HyperConnection
        # selects the 2D sub-input first, then RMSNorm is applied to that input.
        residual_attn = hidden
        attn_input, post_attn, comb_attn = self.hc.hc_pre(
            hidden,
            self.hc.hc_attn_fn,
            self.hc.hc_attn_scale,
            self.hc.hc_attn_base,
        )
        attn_input = self.input_layernorm(attn_input)
        attn_output = self.self_attn(attn_input)
        hidden = self.hc.hc_post(attn_output, residual_attn, post_attn, comb_attn)

        residual_ffn = hidden
        ffn_input, post_ffn, comb_ffn = self.hc.hc_pre(
            hidden,
            self.hc.hc_ffn_fn,
            self.hc.hc_ffn_scale,
            self.hc.hc_ffn_base,
        )
        ffn_input = self.post_attention_layernorm(ffn_input)
        dsa = getattr(get_forward_context().metadata, "dsa_metadata", None)
        cp_ctx = getattr(dsa, "v4_cp_context", None)
        if cp_ctx is not None:
            # Gather CP query rows before MoE so every expert collective sees the same token set.
            ffn_input = cp_ctx.gather_restore(ffn_input)
        ffn_output = self.mlp(ffn_input, input_ids) if isinstance(self.mlp, DeepseekV4MoE) else self.mlp(ffn_input)
        if cp_ctx is not None:
            # Restore CP-local rows before combining with the local residual and gates.
            ffn_output = cp_ctx.shard_rows(ffn_output)
        return self.hc.hc_post(ffn_output, residual_ffn, post_ffn, comb_ffn)


def _build_rotary_tables(
    cfg: DeepseekV4Config,
    device: torch.device,
) -> tuple[DeepseekV4RotaryEmbedding, DeepseekV4RotaryEmbedding]:
    # Match the native loader's fallback to max_position_embeddings for the
    # original context length, rather than the nested rope_scaling value.
    # Compressed caches use compress_rope_theta and no mscale amplitude,
    # matching the native C4/C128 cache groups.
    rotary, compress_rotary = (
        DeepseekV4RotaryEmbedding(
            cfg.qk_rope_head_dim,
            cfg.max_position_embeddings,
            cfg.rope_scaling_factor,
            theta,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
            cfg.max_position_embeddings,
            dtype=cfg.dtype,
            device=device,
        )
        for theta in (cfg.rope_theta, cfg.compress_rope_theta)
    )
    return rotary, compress_rotary


class _DeepseekV4ForwardSetup:
    cfg: DeepseekV4Config
    rotary: DeepseekV4RotaryEmbedding
    compress_rotary: DeepseekV4RotaryEmbedding

    def _prepare_dsa_forward(self, positions: torch.Tensor) -> DeepseekV4CpContext | None:
        context = get_forward_context()
        metadata = context.metadata
        backend = cast("DsaAttentionBackend", context.attention_backend)
        cp_ctx = None
        if (
            self.cfg.cp_size > 1
            and len(metadata.q_cu_seq_lens_host_values) > 1
            and (metadata.is_prefill or metadata.is_chunked_prefill)
        ):
            cp_ctx = build_deepseek_v4_cp_context(
                self.cfg.cp_size,
                self.cfg.cp_rank,
                *cp_host_seq_lens(metadata, include_prefix=True),
                positions.device,
            )

        graph_mode = metadata.dsa_graph_mode
        if not graph_mode or metadata.dsa_metadata is None:
            backend.reset_forward(metadata)
            metadata.dsa_graph_mode = graph_mode
            metadata.dsa_positions = positions.to(torch.int64).contiguous()
            metadata.dsa_cos_sin = self.rotary.cos_sin_cache
            metadata.dsa_c4_cos_sin = metadata.dsa_c128_cos_sin = self.compress_rotary.cos_sin_cache
            backend.prepare_dsa_metadata_for_forward(metadata, cp_context=cp_ctx)
        return cp_ctx


class DeepseekV4Model(_DeepseekV4ForwardSetup, nn.Module):
    """DeepSeek-V4 transformer body."""

    capture_pre_hc_head = False

    def __init__(self, cfg: DeepseekV4Config, device: torch.device) -> None:
        dtype = cfg.dtype
        super().__init__()
        self.cfg = cfg
        tp = cfg.tp_size
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // tp, tp, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList([DeepseekV4DecoderLayer(cfg, i, device) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        # Model-level HyperConnection head: merges the hc_mult residual streams
        # back into a single hidden vector before the final norm. Unlike the
        # per-layer hc_pre (which uses mix_hc=(2+mult)*mult), the head uses a
        # plain [hc_mult, hc_dim] hc_fn + [hc_mult] base + [1] scale.
        hc_dim = cfg.hc_mult * cfg.hidden_size
        self.hc_head_fn = nn.Parameter(torch.empty(cfg.hc_mult, hc_dim, dtype=torch.float32, device=device))
        self.hc_head_base = nn.Parameter(torch.empty(cfg.hc_mult, dtype=torch.float32, device=device))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32, device=device))
        self.rotary, self.compress_rotary = _build_rotary_tables(cfg, device)
        self.aux_hidden_capture = AuxHiddenCapture(
            cfg.layers_to_capture,
            transform=lambda hidden: hidden.mean(dim=1),
        )

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embed_tokens(input_ids)
        cp_ctx = self._prepare_dsa_forward(positions)
        # Expand hidden into hc_mult parallel residual streams for the
        # HyperConnection decoder layers (C++ flat_hc does this reshape).
        if cp_ctx is not None:
            # Queries use CP-local rows; MoE token IDs retain global order.
            hidden = cp_ctx.shard_rows(hidden)
        aux_hidden_buffer = self.aux_hidden_capture.create_buffer(hidden)
        hidden = hidden.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
        for layer_id, layer in enumerate(self.layers):
            hidden = layer(hidden, input_ids)
            self.aux_hidden_capture.capture_layer(layer_id, hidden, None, aux_hidden_buffer)
            record_layer_event(layer_id)
        if cp_ctx is not None:
            hidden = cp_ctx.gather_restore(hidden)
            if aux_hidden_buffer is not None:
                aux_hidden_buffer = cp_ctx.gather_restore(aux_hidden_buffer)
        if aux_hidden_buffer is None and self.capture_pre_hc_head:
            aux_hidden_buffer = hidden.flatten(1)
        hidden = _hc_head_merge(hidden, self.hc_head_fn, self.hc_head_base, self.hc_head_scale, self.cfg)
        return self.aux_hidden_capture.finalize(self.norm(hidden), aux_hidden_buffer)


class DeepseekV4ForCausalLM(PyModelBase):
    """DeepSeek-V4 causal LM driven by the C++ PyCausalLM bridge."""

    _fill_missing_attention_offsets = False

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.cfg = DeepseekV4Config.from_dict(config, parallel_config)
        self.model = DeepseekV4Model(self.cfg, device)
        tp = self.cfg.tp_size
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=device,
        )

    def _load_dsv4_attention(
        self,
        attention: DeepseekV4Attention,
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
    ) -> None:
        layer_id = attention.layer_id
        attention_prefix = _find_checkpoint_prefix(
            loader,
            (
                checkpoint_prefix + "attn.",
                checkpoint_prefix + "self_attn.",
            ),
            ("wq_a.weight", "wkv.weight"),
        )
        if attention_prefix is None:
            raise KeyError(f"DeepSeek-V4 layer {layer_id} attention weights not found")
        if self._fill_missing_attention_offsets:
            load_projection = partial(
                load_w8a8_dynamic_projection,
                loader,
                require_weight_and_scale=True,
                fill_missing_offset=True,
                description="DeepSeek-V4 W8A8",
            )
        else:
            load_projection = partial(
                loader.load_projection,
                suffixes=("weight", "weight_scale", "weight_offset"),
            )

        parameter_prefix = f"model.layers.{layer_id}."
        attention_parameter_prefix = parameter_prefix + "self_attn."
        if attention.indexer is not None:
            loader.load_projection(
                attention_prefix + "indexer.wq_b",
                attention_parameter_prefix + "indexer.wq_b",
                ("weight", "weight_scale", "weight_offset"),
            )
            loader.copy_in(
                attention_parameter_prefix + "indexer.weights_proj.weight",
                loader.get_tensor(attention_prefix + "indexer.weights_proj.weight"),
            )
            self._load_dsv4_compressor(
                loader,
                attention_prefix + "indexer.",
                attention_parameter_prefix + "indexer.compressor_",
            )

        load_projection(attention_prefix + "wq_a", attention_parameter_prefix + "q_a_proj")
        load_projection(
            attention_prefix + "wq_b",
            attention_parameter_prefix + "q_b_proj",
            shard_dims={"weight": 0, "weight_scale": 0, "weight_offset": 0},
        )
        load_projection(attention_prefix + "wkv", attention_parameter_prefix + "kv_proj")

        loader.load_projection(
            attention_prefix + "wo_a", attention_parameter_prefix + "o_a_proj", ("weight",), {"weight": 0}
        )
        loader.load_projection(
            attention_prefix + "wo_b", attention_parameter_prefix + "o_b_proj", ("weight",), {"weight": 1}
        )
        loader.copy_in(
            attention_parameter_prefix + "q_a_layernorm.weight",
            loader.get_tensor(attention_prefix + "q_norm.weight"),
        )
        loader.copy_in(
            attention_parameter_prefix + "kv_a_layernorm.weight",
            loader.get_tensor(attention_prefix + "kv_norm.weight"),
        )

        sink_key = _find_checkpoint_key(
            loader,
            (
                attention_prefix + "attn_sink",
                attention_prefix + "attn_sink.weight",
            ),
        )
        if sink_key is not None:
            sink = loader.get_tensor(sink_key)
            if sink.dim() == 1 and sink.size(0) == self.cfg.n_heads and self.cfg.tp_size > 1:
                sink = loader.shard(sink, dim=0)
            loader.copy_in(attention_parameter_prefix + "attn_sink", sink)
            attention.attn_sink_loaded = True

        loader.copy_in(
            parameter_prefix + "input_layernorm.weight",
            loader.get_tensor(checkpoint_prefix + "attn_norm.weight"),
        )
        loader.copy_in(
            parameter_prefix + "post_attention_layernorm.weight",
            loader.get_tensor(checkpoint_prefix + "ffn_norm.weight"),
        )
        for part in ("attn", "ffn"):
            for suffix in ("fn", "scale", "base"):
                name = f"hc_{part}_{suffix}"
                loader.copy_in(
                    parameter_prefix + "hc." + name,
                    loader.get_tensor(checkpoint_prefix + name),
                )
        if attention.compress_ratio > 1:
            self._load_dsv4_compressor(
                loader,
                attention_prefix,
                attention_parameter_prefix + "cmp_",
            )
        attention.process_weights_after_loading()

    def _load_dsv4_decoder_layer(
        self,
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
        layer_id: int,
    ) -> None:
        layers = cast("nn.ModuleList", self.model.layers)
        layer = cast("DeepseekV4DecoderLayer", layers[layer_id])
        self._load_dsv4_attention(layer.self_attn, loader, checkpoint_prefix)
        mlp = layer.mlp
        if isinstance(mlp, DeepseekV4MoE):
            self._load_dsv4_moe(mlp, loader, checkpoint_prefix, layer_id)
        else:
            self._load_dsv4_dense_mlp(loader, checkpoint_prefix, layer_id)
        mlp.process_weights_after_loading()

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        cfg = self.cfg
        loader = W8A8WeightLoader(
            self,
            state_dicts,
            cfg.tp_size,
            cfg.tp_rank,
            src_prefixes=("", "model."),
            name_aliases={
                "embed.weight": ("embed.weight", "embed_tokens.weight"),
                "norm.weight": ("norm.weight", "final_layernorm.weight"),
                "lm_head.weight": (
                    "lm_head.weight",
                    "model.lm_head.weight",
                    "model.head.weight",
                    "head.weight",
                ),
            },
        )

        head_weights = {
            name: loader.get_tensor(name) for name in ("norm.weight", "hc_head_fn", "hc_head_base", "hc_head_scale")
        }
        embed = loader.get_tensor("embed.weight")
        loader.copy_shard("lm_head.weight", dim=0)
        loader.copy_in("model.embed_tokens.weight", loader.shard(embed, dim=1))

        for i in range(cfg.n_layers):
            self._load_dsv4_decoder_layer(loader, f"layers.{i}.", i)

        for name, tensor in head_weights.items():
            loader.copy_in("model." + name, tensor)

    @staticmethod
    def _load_dsv4_compressor(
        loader: W8A8WeightLoader,
        parent_prefix: str,
        parameter_prefix: str,
    ) -> None:
        checkpoint_prefix = _find_checkpoint_prefix(
            loader,
            (parent_prefix + "compressor.", parent_prefix + "compress."),
            _DSV4_COMPRESSOR_PROBES,
        )
        if checkpoint_prefix is None:
            message = f"DeepSeek-V4 compressor weights not found under {parent_prefix}"
            raise KeyError(message)
        tensors: dict[str, torch.Tensor] = {}
        for parameter_suffix, source_suffixes in _DSV4_COMPRESSOR_PARAMETER_ALIASES.items():
            source_key = _require_checkpoint_key(
                loader,
                tuple(checkpoint_prefix + suffix for suffix in source_suffixes),
                f"DeepSeek-V4 compressor {parameter_suffix}",
            )
            tensors[parameter_suffix] = loader.get_tensor(source_key)
        wkv_key = _find_checkpoint_key(
            loader,
            tuple(checkpoint_prefix + suffix for suffix in _DSV4_COMPRESSOR_WKV_ALIASES),
        )
        if wkv_key is not None:
            wkv = loader.get_tensor(wkv_key)
        else:
            wk_key = _require_checkpoint_key(
                loader,
                tuple(checkpoint_prefix + suffix for suffix in _DSV4_COMPRESSOR_WK_ALIASES),
                "DeepSeek-V4 compressor K projection",
            )
            wv_key = _require_checkpoint_key(
                loader,
                tuple(checkpoint_prefix + suffix for suffix in _DSV4_COMPRESSOR_WV_ALIASES),
                "DeepSeek-V4 compressor V projection",
            )
            wkv = torch.cat(
                [loader.get_tensor(wk_key), loader.get_tensor(wv_key)],
                dim=0,
            )
        loader.copy_in(parameter_prefix + "wkv.weight", wkv)

        for parameter_suffix, tensor in tensors.items():
            loader.copy_in(parameter_prefix + parameter_suffix, tensor)

    @staticmethod
    def _load_dsv4_dense_mlp(
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
        layer_id: int,
    ) -> None:
        """Load a dense W8A8 MLP using the key aliases accepted by C++."""
        source_prefix, (gate_name, up_name, down_name) = _resolve_mlp_projection_names(
            loader, checkpoint_prefix + "ffn.", checkpoint_prefix + "mlp."
        )
        parameter_prefix = f"model.layers.{layer_id}.mlp."
        suffixes = ("weight", "weight_scale", "weight_offset")
        for suffix in suffixes:
            gate = loader.load_shard(source_prefix + gate_name + "." + suffix, dim=0)
            up = loader.load_shard(source_prefix + up_name + "." + suffix, dim=0)
            loader.copy_in(parameter_prefix + "gate_up_proj." + suffix, torch.cat([gate, up], dim=0))
        loader.load_projection(source_prefix + down_name, parameter_prefix + "down_proj", suffixes, {"weight": 1})

    @staticmethod
    def _load_dsv4_moe(
        mlp: DeepseekV4MoE,
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
        layer_id: int,
    ) -> None:
        source_prefix = _find_checkpoint_prefix(
            loader,
            (checkpoint_prefix + "ffn.", checkpoint_prefix + "mlp."),
            ("experts.0.gate_proj.weight", "experts.0.w1.weight"),
        )
        if source_prefix is None:
            message = f"DeepSeek-V4 MoE weights not found under {checkpoint_prefix}"
            raise KeyError(message)
        cfg = mlp.cfg
        parameter_prefix = f"model.layers.{layer_id}.mlp."
        gate_weight_key = _require_checkpoint_key(
            loader,
            (source_prefix + "gate.weight", checkpoint_prefix + "gate.weight"),
            f"DeepSeek-V4 layer {layer_id} routing gate weight",
        )
        gate_prefix = gate_weight_key.removesuffix("weight")
        if mlp.tid2eid is not None:
            metadata_aliases = ("tid2eid", "tid2eid.weight")
            metadata_parameter = "tid2eid"
            gate_type = "hash"
        else:
            metadata_aliases = ("bias", "e_score_correction_bias")
            metadata_parameter = "e_score_correction_bias"
            gate_type = "non-hash"
        gate_metadata_key = _require_checkpoint_key(
            loader,
            tuple(gate_prefix + suffix for suffix in metadata_aliases),
            f"DeepSeek-V4 layer {layer_id} {gate_type} gate checkpoint tensor",
        )
        routing_weight = loader.get_tensor(gate_weight_key)
        routing_metadata = loader.get_tensor(gate_metadata_key)
        tp = mlp.moe_tp_size
        tp_rank = mlp.moe_tp_rank
        start = mlp.start_expert_id
        nepr = mlp.num_experts_per_rank
        w13 = mlp.get_parameter("experts_w13")
        w2 = mlp.get_parameter("experts_w2")
        w13_scale = mlp.get_buffer("experts_w13_scale")
        w13_scale_second = mlp.get_buffer("experts_w13_scale_second")
        w2_scale = mlp.get_buffer("experts_w2_scale")
        w2_scale_second = mlp.get_buffer("experts_w2_scale_second")
        w13_scale_bias = mlp.get_buffer("experts_w13_scale_bias")
        w2_scale_bias = mlp.get_buffer("experts_w2_scale_bias")

        def _shard_fused(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
            if tp > 1:
                first = loader.shard(first, dim=0, world=tp, rank=tp_rank, contiguous=False)
                second = loader.shard(second, dim=0, world=tp, rank=tp_rank, contiguous=False)
            return torch.cat([first, second], dim=0)

        def _read_expert_weight(key: str, shape: tuple[int, ...]) -> torch.Tensor:
            weight = loader.get_tensor(key)
            _require_shape(weight, shape, key)
            if weight.dtype != torch.int8:
                raise ValueError(f"DeepSeek-V4 expert weight {key} must use INT8 storage")
            return weight

        probe = source_prefix + f"experts.{start}."
        _, (gate_name, up_name, down_name) = _resolve_mlp_projection_names(loader, probe)
        probe_gate = loader.get_tensor(probe + gate_name + ".weight")
        if probe_gate.dtype != torch.int8 or probe_gate.dim() != 2 or probe_gate.shape[1] != cfg.hidden_size:
            raise ValueError(
                "DeepSeek-V4 expert gate weight must be a two-dimensional INT8 tensor "
                f"with input width {cfg.hidden_size}, got dtype={probe_gate.dtype}, "
                f"shape={tuple(probe_gate.shape)}"
            )
        if probe_gate.shape[0] == cfg.moe_intermediate_size:
            is_w4a8 = False
        elif probe_gate.shape[0] * 2 == cfg.moe_intermediate_size:
            is_w4a8 = True
        else:
            raise ValueError(
                "DeepSeek-V4 expert gate weight rows must match either W8A8 or packed W4A8 layout: "
                f"rows={probe_gate.shape[0]}, intermediate_size={cfg.moe_intermediate_size}"
            )
        if is_w4a8 and cfg.hidden_size % 2 != 0:
            raise ValueError(f"DeepSeek-V4 packed W4A8 requires an even hidden size, got {cfg.hidden_size}")
        probe_down_bias = None
        if is_w4a8:
            probe_down_bias = loader.get_tensor(probe + down_name + ".scale_bias")
            if tp > 1:
                probe_down_bias = loader.shard(probe_down_bias, dim=1, world=tp, rank=tp_rank)
        se = source_prefix + "shared_experts."
        shared_names = None
        if loader.has(se + "gate_proj.weight") or loader.has(se + "w1.weight"):
            _, shared_names = _resolve_mlp_projection_names(loader, se)

        loader.copy_in(parameter_prefix + "gate.weight", routing_weight)
        loader.copy_in(parameter_prefix + metadata_parameter, routing_metadata)
        mlp.w4a8_dynamic = is_w4a8
        pretranspose = not is_w4a8 and mlp.pretranspose_w8a8_weights
        device = w13.device
        packed_divisor = 2 if is_w4a8 else 1
        inter_local = cfg.moe_intermediate_size // tp
        gate_shape = tuple(probe_gate.shape)
        down_shape = (cfg.hidden_size // packed_divisor, cfg.moe_intermediate_size)
        w13_shape = (2 * inter_local // packed_divisor, cfg.hidden_size)
        w2_shape = (cfg.hidden_size // packed_divisor, inter_local)
        if pretranspose:
            w13_shape = w13_shape[::-1]
            w2_shape = w2_shape[::-1]
        w13.data = torch.empty(nepr, *w13_shape, dtype=torch.int8, device=device)
        w2.data = torch.empty(nepr, *w2_shape, dtype=torch.int8, device=device)
        w13_scale.data = torch.empty(nepr, 2 * inter_local, 1, dtype=torch.float32, device=device)
        w2_scale.data = w2_scale.new_empty(
            (nepr, cfg.hidden_size, 1), dtype=torch.float32 if is_w4a8 else w2_scale.dtype
        )
        if probe_down_bias is not None:
            w13_scale_bias.data = torch.empty_like(w13_scale)
            w2_scale_bias.data = torch.empty(nepr, *probe_down_bias.shape, dtype=torch.float32, device=device)
        for local_idx in range(nepr):
            e = source_prefix + f"experts.{start + local_idx}."
            gate_weight = probe_gate if local_idx == 0 else _read_expert_weight(e + gate_name + ".weight", gate_shape)
            up_weight = _read_expert_weight(e + up_name + ".weight", gate_shape)
            w2_j = _read_expert_weight(e + down_name + ".weight", down_shape)
            # Legacy exports can share the gate scale with the up projection.
            gate_scale = loader.get_tensor(e + gate_name + ".weight_scale")
            up_scale_key = e + up_name + ".weight_scale"
            up_scale = loader.get_tensor(up_scale_key) if loader.has(up_scale_key) else gate_scale
            down_scale_key = e + down_name + ".weight_scale"
            down_scale = loader.get_tensor(down_scale_key)
            _require_shape(down_scale, tuple(w2_scale[local_idx].shape), down_scale_key)
            s13 = _shard_fused(gate_scale, up_scale)
            _require_shape(s13, tuple(w13_scale[local_idx].shape), f"{e}gate/up weight_scale")
            w13_j = _shard_fused(gate_weight, up_weight)
            if tp > 1:
                w2_j = loader.shard(w2_j, dim=1, world=tp, rank=tp_rank)
            if pretranspose:
                # Transpose one checkpoint expert on the host before transfer.
                # This avoids retaining a second copy of a whole layer in HBM.
                w13_j = w13_j.t().contiguous()
                w2_j = w2_j.t().contiguous()
            w13[local_idx].copy_(w13_j)
            w2[local_idx].copy_(w2_j)
            w13_scale[local_idx].copy_(s13)
            w2_scale[local_idx].copy_(down_scale)
            if probe_down_bias is not None:
                gate_second_key = e + gate_name + ".weight_scale_second"
                if loader.has(gate_second_key):
                    s1_second = loader.get_tensor(gate_second_key)
                    up_second_key = e + up_name + ".weight_scale_second"
                    s3_second = loader.get_tensor(up_second_key) if loader.has(up_second_key) else s1_second
                    s13_second = _shard_fused(s1_second, s3_second)
                    if w13_scale_second.numel() == 0:
                        w13_scale_second.data = torch.empty(nepr, *s13_second.shape, dtype=torch.float32, device=device)
                    w13_scale_second[local_idx].copy_(s13_second)
                sb13 = _shard_fused(
                    loader.get_tensor(e + gate_name + ".scale_bias"),
                    loader.get_tensor(e + up_name + ".scale_bias"),
                )
                _require_shape(sb13, tuple(w13_scale_bias[local_idx].shape), f"{e}gate/up scale_bias")
                w13_scale_bias[local_idx].copy_(sb13)
                down_second_key = e + down_name + ".weight_scale_second"
                if loader.has(down_second_key):
                    s2_second = loader.get_tensor(down_second_key)
                    if tp > 1:
                        s2_second = loader.shard(s2_second, dim=1, world=tp, rank=tp_rank)
                    if w2_scale_second.numel() == 0:
                        w2_scale_second.data = torch.empty(nepr, *s2_second.shape, dtype=torch.float32, device=device)
                    w2_scale_second[local_idx].copy_(s2_second)
                if local_idx == 0:
                    s2_bias = probe_down_bias
                else:
                    down_bias_key = e + down_name + ".scale_bias"
                    s2_bias = loader.get_tensor(down_bias_key)
                    if tp > 1:
                        s2_bias = loader.shard(s2_bias, dim=1, world=tp, rank=tp_rank)
                    _require_shape(s2_bias, tuple(w2_scale_bias[local_idx].shape), down_bias_key)
                w2_scale_bias[local_idx].copy_(s2_bias)
        shared_gate_key = _find_checkpoint_key(
            loader, (source_prefix + "shared_expert_gate.weight", source_prefix + "shared_experts_gate.weight")
        )
        if shared_gate_key is not None:
            loader.copy_in(
                parameter_prefix + "shared_expert_gate.weight",
                loader.get_tensor(shared_gate_key),
            )
            mlp.shared_expert_gate_is_loaded = True
        if shared_names is not None:
            shared_gate_name, shared_up_name, shared_down_name = shared_names
            shared_prefix = parameter_prefix + "shared_experts."
            gate = se + shared_gate_name
            up = se + shared_up_name
            down = se + shared_down_name
            se_w13 = _shard_fused(loader.get_tensor(gate + ".weight"), loader.get_tensor(up + ".weight"))
            loader.copy_in(shared_prefix + "gate_up_proj.weight", se_w13)
            for suffix in (".weight_scale", ".weight_offset"):
                if loader.has(gate + suffix):
                    fused = _shard_fused(loader.get_tensor(gate + suffix), loader.get_tensor(up + suffix))
                    loader.copy_in(shared_prefix + "gate_up_proj" + suffix, fused[: se_w13.size(0)])
            se_w2 = loader.get_tensor(down + ".weight")
            if tp > 1:
                se_w2 = loader.shard(se_w2, dim=1, world=tp, rank=tp_rank)
            loader.copy_in(shared_prefix + "down_proj.weight", se_w2)
            for suffix in (".weight_scale", ".weight_offset"):
                if loader.has(down + suffix):
                    loader.copy_in(shared_prefix + "down_proj" + suffix, loader.get_tensor(down + suffix))

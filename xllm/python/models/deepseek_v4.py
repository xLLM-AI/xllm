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
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Callable, Sequence, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from xllm_kernel.ops.gemm import grouped_matmul
from xllm_kernel.ops.moe import dispatch_ffn_combine, has_dispatch_ffn_combine, moe_init_routing_v2, moe_token_unpermute
from xllm_kernel.ops.normalization import has_rms_norm_cast, rms_norm_cast

from xllm.python.attention.backend import LayerCache
from xllm.python.attention.csa_attention import (
    _CompressedAttentionCacheMapping,
    _get_layer_cache_tensor,
    _scatter_by_slot,
)
from xllm.python.attention.dsa_metadata import DsaMetadata
from xllm.python.layers.attention import Attention
from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.layernorm import RMSNorm
from xllm.python.layers.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python.layers.moe_parallel import TokenParallelLayout, dp_gather_tokens, shared_expert_stream
from xllm.python.layers.rotary_embedding import _expand_half_rope_cos_sin
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    in_acl_graph,
    record_layer_event,
)
from xllm.python.model_executor.v4_cp_context import DeepseekV4CpContext, build_deepseek_v4_cp_context
from xllm.python.model_loader import W8A8WeightLoader
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import PyModelBase
from xllm.python.models.deepseek_v32 import (
    DeepseekV3MLP,
    DeepseekYarnRotaryEmbedding,
    W8A8DynamicLinear,
    _tp_rank_from_device,
)

try:
    from xllm.python import distributed
except Exception:  # pragma: no cover - distributed is optional in tests
    distributed = None  # type: ignore[assignment]

try:
    from xllm.python import kernels
except Exception:  # pragma: no cover - kernels need the compiled lib
    kernels = None  # type: ignore[assignment]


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


def _pick(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _find_checkpoint_key(loader: W8A8WeightLoader, candidates: Sequence[str]) -> str | None:
    """Return the first checkpoint key present in compatibility order."""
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


def _require_tensor(
    loader: W8A8WeightLoader,
    key: str,
    description: str,
) -> torch.Tensor:
    """Return the tensor at a mandatory single checkpoint key."""
    return loader.get_tensor(_require_checkpoint_key(loader, (key,), description))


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
    """Return the first module prefix containing a supported probe tensor."""
    return next(
        (prefix for prefix in candidates if any(loader.has(prefix + probe) for probe in probes)),
        None,
    )


_DSV4_MLP_NAME_SCHEMES = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
)

_DSV4_MOE_PREFIX_PROBES = ("experts.0.gate_proj.weight", "experts.0.w1.weight")


def _resolve_dsv4_moe_prefix(
    loader: W8A8WeightLoader,
    checkpoint_prefix: str,
    label: str,
) -> str:
    """Resolve the ffn./mlp. module prefix holding MoE expert weights."""
    moe_prefix = _find_checkpoint_prefix(
        loader,
        (checkpoint_prefix + "ffn.", checkpoint_prefix + "mlp."),
        _DSV4_MOE_PREFIX_PROBES,
    )
    if moe_prefix is None:
        raise KeyError(f"{label} MoE weights not found under {checkpoint_prefix}")
    return moe_prefix


def _resolve_mlp_projection_names(loader: W8A8WeightLoader, checkpoint_prefix: str) -> tuple[str, str, str]:
    """Resolve native ``gate/up/down`` and legacy ``w1/w3/w2`` names."""
    for names in _DSV4_MLP_NAME_SCHEMES:
        if all(loader.has(checkpoint_prefix + name + ".weight") for name in names):
            return names
    expected = " or ".join("/".join(names) for names in _DSV4_MLP_NAME_SCHEMES)
    raise KeyError(f"DeepSeek-V4 MLP projections not found under {checkpoint_prefix}; expected {expected}")


def _compress_kv(
    hidden: torch.Tensor,
    *,
    kv_state: torch.Tensor | None,
    score_state: torch.Tensor | None,
    dsa: Any,
    layer_id: int,
    kv_cache_idx: int,
    score_cache_idx: int,
    compress_ratio: int,
    rope_head_dim: int,
    wkv: torch.Tensor | None,
    wgate: torch.Tensor | None,
    ape: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor | None:
    """Run a DSV4 compressor with caller-owned weights and cache state."""
    if kernels is None or kv_state is None or score_state is None:
        return None
    if wkv is None or wgate is None or norm_weight is None:
        raise RuntimeError("compressor weights must be processed before forward")

    if compress_ratio == 4:
        cos_table = dsa.c4_cos
        sin_table = dsa.c4_sin
    elif compress_ratio == 128:
        cos_table = dsa.c128_cos
        sin_table = dsa.c128_sin
    else:
        cos_table = dsa.cos_table
        sin_table = dsa.sin_table
    if cos_table is None or sin_table is None:
        return None

    block_tables = dsa.block_tables
    kv_block_table = _get_layer_cache_tensor(block_tables, layer_id, kv_cache_idx) if block_tables else None
    score_block_table = _get_layer_cache_tensor(block_tables, layer_id, score_cache_idx) if block_tables else None
    sin_view = sin_table.reshape(-1, sin_table.size(-1)) if sin_table.dim() > 2 else sin_table
    cos_view = cos_table.reshape(-1, cos_table.size(-1)) if cos_table.dim() > 2 else cos_table
    if sin_view.size(-1) * 2 == rope_head_dim:
        sin_view = sin_view.repeat_interleave(2, dim=-1)
        cos_view = cos_view.repeat_interleave(2, dim=-1)

    # C++ keeps the tiling metadata on the host. Only tensor inputs consumed by
    # the AICore kernel are converted to the required BF16 device representation.
    seq_q = dsa.actual_seq_lengths_query
    cp_ctx = getattr(dsa, "v4_cp_context", None)
    if cp_ctx is not None and cp_ctx.enabled():
        seq_q = cp_ctx.global_q_cu_seq_lens.to(seq_q.device)
    start_pos = dsa.start_pos.contiguous() if dsa.start_pos.numel() > 0 else None
    compressed_kv, _, _, _, _ = kernels.compressor(
        x=hidden.to(torch.bfloat16).contiguous(),
        wkv=wkv,
        wgate=wgate,
        kv_state=kv_state,
        score_state=score_state,
        ape=ape,
        norm_weight=norm_weight,
        rope_sin=sin_view.to(device=hidden.device, dtype=torch.bfloat16).contiguous(),
        rope_cos=cos_view.to(device=hidden.device, dtype=torch.bfloat16).contiguous(),
        kv_block_table=kv_block_table,
        score_block_table=score_block_table,
        cu_seqlens=seq_q.contiguous(),
        seqused=None,
        start_pos=start_pos,
        rope_head_dim=rope_head_dim,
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
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    q_lora_rank: int = 1024
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 64
    v_head_dim: int = 0
    # DSV4-specific
    rope_head_dim: int = 64
    o_lora_rank: int = 1024
    o_groups: int = 8
    compress_ratios: list[int] = field(default_factory=list)
    compress_rope_theta: float = 160000.0
    sliding_window: int = 128
    n_activated_experts: int = 6
    n_hash_layers: int = 3
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    scoring_func: str = "sqrtsoftplus"
    scale_fmt: str = "ue8m0"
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
    topk_method: str = "noaux_tc"
    n_group: int = 0
    topk_group: int = 0
    tie_word_embeddings: bool = False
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
    capture_pre_hc_head: bool = False

    def __post_init__(self) -> None:
        if self.sliding_window <= 0:
            raise ValueError("DeepSeek V4 requires a positive sliding_window")

    @classmethod
    def from_dict(cls: type[_ConfigT], d: dict[str, Any]) -> _ConfigT:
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

        return cls(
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
            rope_mscale=float(rope_value("rope_scaling_attn_factor", "attn_factor", 1.0)),
            rope_mscale_all_dim=1.0,
            q_lora_rank=int(_pick(d, "q_lora_rank", default=cls.q_lora_rank)),
            qk_rope_head_dim=int(_pick(d, "qk_rope_head_dim", default=64)),
            rope_head_dim=int(_pick(d, "qk_rope_head_dim", default=64)),
            o_lora_rank=int(_pick(d, "o_lora_rank", default=1024)),
            o_groups=int(_pick(d, "o_groups", default=8)),
            compress_ratios=compress_ratios,
            compress_rope_theta=float(_pick(d, "compress_rope_theta", default=160000.0)),
            sliding_window=max(int(_pick(d, "window_size", "sliding_window", default=0) or 0), 0) or cls.sliding_window,
            n_activated_experts=int(_pick(d, "n_activated_experts", "num_experts_per_tok", default=6)),
            # PyCausalLM reflects the native ModelArgs field as n_hash_layers;
            # direct Hugging Face config dictionaries use num_hash_layers.
            n_hash_layers=int(_pick(d, "n_hash_layers", "num_hash_layers", default=3)),
            hc_mult=int(_pick(d, "hc_mult", default=4)),
            hc_sinkhorn_iters=int(_pick(d, "hc_sinkhorn_iters", default=20)),
            hc_eps=float(_pick(d, "hc_eps", default=1e-6)),
            scoring_func=_pick(d, "scoring_func", default="sqrtsoftplus"),
            scale_fmt=_pick(d, "scale_fmt", default="ue8m0"),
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
            topk_method=_pick(d, "topk_method", default="noaux_tc"),
            n_group=int(_pick(d, "n_group", default=0)),
            topk_group=int(_pick(d, "topk_group", default=0)),
            tie_word_embeddings=bool(_pick(d, "tie_word_embeddings", default=False)),
            tp_size=int(d.get("tp_size", 1)),
            tp_rank=int(d.get("tp_rank", _tp_rank_from_device(d.get("device", "npu:0")))),
            moe_tp_size=int(d.get("moe_tp_size", 1)),
            moe_tp_rank=int(d.get("moe_tp_rank", 0)),
            ep_size=int(d.get("ep_size", d.get("tp_size", 1))),
            ep_rank=int(d.get("ep_rank", d.get("tp_rank", 0))),
            cp_size=int(d.get("cp_size", 1)),
            cp_rank=int(d.get("cp_rank", 0)),
            dp_size=int(d.get("dp_size", 1)),
            dp_rank=int(d.get("dp_rank", 0)),
            layers_to_capture=tuple(int(layer_id) for layer_id in d.get("layers_to_capture", [])),
            capture_pre_hc_head=bool(d.get("capture_pre_hc_head", False)),
        )

    def head_split(self) -> tuple[int, int]:
        return self.n_heads // self.tp_size, 1

    # -- aliases so DSV3.2-reused modules (MoE/MLP) read DSV4 config unchanged --
    @property
    def num_experts_per_tok(self) -> int:
        return self.n_activated_experts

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
                cache = self._build_cache(
                    rotary_dim,
                    max_position_embeddings,
                    scaling_factor,
                    theta,
                    beta_fast,
                    beta_slow,
                    old_context_len,
                    dtype,
                    device,
                )
                self._cache_by_descriptor[descriptor] = cache
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @staticmethod
    def _build_cache(
        rotary_dim: int,
        max_position_embeddings: int,
        scaling_factor: float,
        theta: float,
        beta_fast: int,
        beta_slow: int,
        old_context_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        # Match C++ rotary::apply_deepseek_yarn_rope_scaling() and
        # create_cos_sin_tensor(): build the cache in CPU float32, then perform
        # one final transfer/conversion to the model device and dtype. Computing
        # pow/cos/sin directly on NPU can change BF16 cache entries by one ULP.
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
        # Keep one value per frequency. Call sites repeat_interleave to the
        # same [position, rotary_dim] interleaved layout C++ stores directly.
        cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(device=device, dtype=dtype)
        return cache.contiguous()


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

    def __init__(self, cfg: DeepseekV4Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__(cfg, device)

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
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        tp = cfg.tp_size
        num_heads = cfg.n_heads // tp
        head_dim = cfg.head_dim
        scale = head_dim**-0.5
        super().__init__(
            num_heads=num_heads,
            num_kv_heads=1,
            head_dim=head_dim,
            scale=scale,
            sliding_window=cfg.sliding_window,
            layer_id=layer_id,
        )
        self.cfg = cfg
        self.layer_id = layer_id
        self.num_heads_local = num_heads
        self.head_dim = head_dim
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.nope_head_dim = head_dim - cfg.qk_rope_head_dim
        self.kv_lora_rank = cfg.q_lora_rank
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
        assert cfg.o_groups % tp == 0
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
        compress_ratio = cfg.compress_ratios[layer_id]
        self.indexer: DeepseekV4Indexer | None = (
            DeepseekV4Indexer(cfg, dtype, device) if compress_ratio == 4 and cfg.index_topk > 0 else None
        )
        # Cmp_kv compressor (separate from the indexer compressor). C++ DSA
        # attention has its own CompressorImpl with head_dim_=512 (attention
        # head_dim), distinct from the indexer's head_dim_=128. Weights loaded
        # from attn.compressor.* (not attn.indexer.compressor.*).
        # wkv/wgate out = coff * head_dim (coff=2 for C4, 1 for C128);
        # norm=head_dim; ape=[4, coff*head_dim].
        cmp_hd = head_dim  # attention head_dim=512, NOT index_head_dim=128
        if compress_ratio > 1:
            cmp_coff = 2 if compress_ratio == 4 else 1
            cmp_out = cmp_coff * cmp_hd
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
            self.cmp_norm = RMSNorm(cmp_hd, cfg.rms_norm_eps, dtype=torch.float32, device=device)
            # The compressor kernel consumes these weights as BF16. Keep the
            # checkpoint-facing FP32 parameters and cache one converted copy
            # after loading instead of allocating one on every forward.
            self.register_buffer("_cmp_wkv_bf16", None, persistent=False)
            self.register_buffer("_cmp_wgate_bf16", None, persistent=False)
            self.register_buffer("_cmp_norm_bf16", None, persistent=False)

    def process_weights_after_loading(self) -> None:
        for m in (self.q_a_proj, self.kv_proj, self.q_b_proj):
            m.process_weights_after_loading()
        if hasattr(self.o_a_proj, "process_weights_after_loading"):
            self.o_a_proj.process_weights_after_loading()
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()
        if hasattr(self, "cmp_wkv"):
            self._cmp_wkv_bf16 = self.cmp_wkv.weight.to(torch.bfloat16).contiguous()
            self._cmp_wgate_bf16 = self.cmp_wgate.weight.to(torch.bfloat16).contiguous()
            self._cmp_norm_bf16 = self.cmp_norm.weight.to(torch.bfloat16).contiguous()

    def write_context_kv(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        swa_cache: torch.Tensor,
    ) -> None:
        """Project target hidden states and write DSpark context KV."""
        if hidden.dim() != 2:
            raise ValueError("DeepSeek-V4 DSpark context hidden states must be two-dimensional")
        if slot_mapping.numel() != hidden.shape[0]:
            raise ValueError("DeepSeek-V4 DSpark context slot count mismatch")
        kv = self._project_context_kv(hidden, cos, sin)
        _scatter_by_slot(swa_cache, slot_mapping, kv)

    def _project_context_kv(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Project, normalize, and rotate context KV rows."""
        kv = self.kv_a_layernorm(self.kv_proj(hidden))
        kv = kv.view(-1, 1, self.head_dim)
        kernels.npu_inplace_partial_rotary_mul(
            kv,
            cos,
            sin,
            self.nope_head_dim,
            self.rope_head_dim,
        )
        return kv

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden.shape[0]
        context = get_forward_context()
        backend = context.attention_backend
        dsa = getattr(context.metadata, "dsa_metadata", None)
        cp_ctx = getattr(dsa, "v4_cp_context", None)
        if cp_ctx is not None and cp_ctx.enabled():
            # CP localizes queries, but KV writes require globally ordered hidden rows and positions.
            kv_hidden = cp_ctx.gather_restore(hidden)
        else:
            kv_hidden = hidden

        # q/kv down + up + RoPE (matches run_dsv4_preprocess_fallback).
        # W8A8 path (C++ deepseek_sparse_attention.cpp:396-413): q_a_proj does
        # dynamic_quant internally; then rms_norm_dynamic_quant fuses the q_a
        # RMSNorm with a second dynamic quant, producing qr (int8) +
        # qr_pertoken_scale; q_b_proj consumes that pre-quantized qr (no
        # re-quant). The indexer reuses the same qr + qr_pertoken_scale in
        # build_query, so stash them on the backend for _run_indexer.
        q_a = self.q_a_proj(hidden)
        qr, qr_pertoken_scale = kernels.rms_norm_dynamic_quant(q_a, self.q_a_layernorm.weight, self.cfg.rms_norm_eps)
        q = self.q_b_proj.forward_quantized(qr, qr_pertoken_scale).view(num_tokens, self.num_heads_local, self.head_dim)
        q = kernels.rms_norm(q, self.q_rms_gamma, self.cfg.rms_norm_eps)

        # The compact Python cache stores half-width per-token cos/sin; expand
        # it to the C++ interleaved [M, rope_head_dim] kernel layout.
        cos, sin = _expand_half_rope_cos_sin(cos_sin_cache.index_select(0, positions.long()))
        kernels.npu_inplace_partial_rotary_mul(q, cos, sin, self.nope_head_dim, self.rope_head_dim)

        if cp_ctx is not None and cp_ctx.enabled():
            kv_cos, kv_sin = cp_ctx.global_rope(self.cfg.compress_ratios[self.layer_id])
            if kv_cos is None or kv_sin is None:
                raise RuntimeError("DeepSeek-V4 prefill CP requires global KV RoPE tables")
        else:
            kv_cos, kv_sin = cos, sin
        kv_tensor = self._project_context_kv(kv_hidden, kv_cos, kv_sin)

        # Attach the compressor/indexer callbacks so the backend can invoke them.
        if self.indexer is not None and hasattr(backend, "attach_indexer"):
            backend.attach_indexer(self._run_indexer)
        if hasattr(backend, "attach_compressor"):
            backend.attach_compressor(self._run_compressor)

        # Pass hidden to backend so compressor/indexer can access it.
        backend._current_hidden = hidden
        backend._current_kv_hidden = kv_hidden
        # Stash the W8A8 pre-quantized query (int8 qr + per-token scale) for the
        # indexer build_query path (mirrors C++ select_qli's qr/qr_pertoken_scale).
        backend._current_qr = qr
        backend._current_qr_pertoken_scale = qr_pertoken_scale
        attn_out = backend.execute(q, kv_tensor, kv_tensor, self)
        # Native DSA rotates the attention output back before o_a/o_b.
        kernels.npu_inplace_partial_rotary_mul(
            attn_out,
            cos,
            sin,
            self.nope_head_dim,
            self.rope_head_dim,
            inverse=True,
        )
        # Two-stage output projection (o_a -> grouped -> o_b).
        num_tokens = attn_out.size(0)
        out = attn_out.view(num_tokens, self.n_local_groups, -1)
        # Match C++ DSAttentionImpl exactly. A flattened F.linear is
        # mathematically equivalent but selects a different NPU accumulation
        # path and produces layer-by-layer BF16 drift.
        wo_a = self.o_a_proj.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o_low = torch.einsum("tgd,grd->tgr", out, wo_a)
        o = self.o_b_proj(o_low.reshape(num_tokens, -1))
        # o_b_proj is RowParallelLinear with reduce_results=True (default),
        # which internally calls tp_all_reduce. Do NOT call tp_all_reduce again
        # here — that would be a duplicate collective (the expert analysis
        # identified this as a cause of HCCL deadlock / 507015).
        return o

    def _run_compressor(
        self,
        layer_id: int,
        layer_cache: LayerCache,
        dsa: DsaMetadata,
        mapping: _CompressedAttentionCacheMapping,
        compress_ratio: int,
    ) -> torch.Tensor | None:
        """Cmp_kv compressor callback (attention-level, head_dim=512).

        Mirrors C++ DSAttentionImpl's compressor_->forward
        (deepseek_sparse_attention.cpp:840-852): uses the attention's own
        CompressorImpl with head_dim_=512, NOT the indexer's head_dim_=128.
        Weights from attn.compressor.* (loaded separately from indexer's).
        """
        if not hasattr(self, "cmp_wkv"):
            return None
        backend = get_forward_context().attention_backend
        hidden = getattr(backend, "_current_kv_hidden", None)
        if hidden is None:
            return None
        return _compress_kv(
            hidden,
            kv_state=layer_cache.compress_kv_state,
            score_state=layer_cache.compress_score_state,
            dsa=dsa,
            layer_id=layer_id,
            kv_cache_idx=mapping.kv_state_cache_idx,
            score_cache_idx=mapping.score_state_cache_idx,
            compress_ratio=compress_ratio,
            rope_head_dim=self.cfg.qk_rope_head_dim,
            wkv=self._cmp_wkv_bf16,
            wgate=self._cmp_wgate_bf16,
            ape=self.cmp_ape,
            norm_weight=self._cmp_norm_bf16,
            norm_eps=self.cfg.rms_norm_eps,
        )

    def _run_indexer(
        self,
        layer_id: int,
        layer_cache: LayerCache,
        dsa: DsaMetadata,
        mapping: _CompressedAttentionCacheMapping,
    ) -> torch.Tensor | None:
        """Indexer callback: returns top-k compressed block indices."""
        if self.indexer is not None:
            backend = get_forward_context().attention_backend
            qr = getattr(backend, "_current_qr", None)
            qr_pertoken_scale = getattr(backend, "_current_qr_pertoken_scale", None)
            hidden = getattr(backend, "_current_hidden", None)
            kv_hidden = getattr(backend, "_current_kv_hidden", hidden)
            return self.indexer.select_qli_dsv4(
                layer_id,
                layer_cache,
                dsa,
                mapping,
                qr,
                qr_pertoken_scale,
                hidden,
                kv_hidden,
            )
        return None


# ---------------------------------------------------------------------------
# Indexer + Compressor
# ---------------------------------------------------------------------------


class DeepseekV4Indexer(nn.Module):
    """DeepSeek-V4 indexer: Hadamard rotation + compressor + quant lightning.

    Faithful to the C++ ``DeepseekV4IndexerImpl`` (deepseek_v4_indexer.cpp):
    Hadamard-rotates the compressed key, runs the NSA compressor, scatters the
    compressed key into the paged index cache, then runs the quantized lightning
    indexer to pick top-k compressed blocks.
    """

    def __init__(self, cfg: DeepseekV4Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        self.topk = cfg.index_topk
        self.dtype = dtype
        self.hadamard_scale = cfg.index_head_dim**-0.5 if cfg.index_head_dim else 1.0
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
        layer_id: int,
        layer_cache: LayerCache,
        dsa: DsaMetadata,
        mapping: _CompressedAttentionCacheMapping,
        qr: torch.Tensor | None,
        qr_pertoken_scale: torch.Tensor | None,
        hidden: torch.Tensor,
        kv_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Quantized lightning indexer: returns top-k compressed block indices.

        Faithful port of C++ ``DeepseekV4IndexerImpl::select_qli``
        (deepseek_v4_indexer.cpp:393-555). The C++ path does NOT just read a
        pre-filled index cache -- it rebuilds it every call:
          build_query(qr, qr_pertoken_scale) -> q; partial RoPE + Hadamard(q);
          compress_kv(hidden) -> kv; Hadamard(kv); dynamic_quant_int8(kv) ->
          kv_quant + kv_scale; scatter kv_quant -> index_cache, kv_scale ->
          indexer_scale (via slot_mapping); then quant_lightning_indexer.
        Python mirrors that, otherwise index_cache/indexer_scale hold stale or
        uninitialized data and the returned topk addresses out-of-range blocks
        (507015 aicore in sparse_attn_sharedkv).
        """
        if kernels is None or layer_cache.index is None:
            return torch.empty(0, dtype=torch.int32)
        index_cache = layer_cache.index
        device = index_cache.device
        # --- build_query (C++ 310-335): wq_b W8A8 matmul over pre-quantized qr. ---
        if qr is not None and qr_pertoken_scale is not None:
            q_idx = self.wq_b.forward_quantized(qr, qr_pertoken_scale).view(-1, self.n_head, self.head_dim)
        else:
            q_idx = self.wq_b(qr).view(-1, self.n_head, self.head_dim)
        # --- partial RoPE on q (C++ 417-422): apply_partial_rope over
        # [rope_start_dim:rope_start_dim+rope_head_dim]. Uses the DEFAULT RoPE
        # table (cos/sin) indexed by positions, 2D [M, rope_dim], NOT the
        # compressed c4 table. Mirrors C++ apply_partial_rope ->
        # npu_inplace_partial_rotary_mul (deepseek_sparse_attention.cpp:151-190).
        rope_start_dim = max(self.head_dim - self.rope_dim, 0)
        cos_table = dsa.cos_table
        sin_table = dsa.sin_table
        if cos_table is not None and sin_table is not None and self.rope_dim > 0:
            cos_v = cos_table.reshape(-1, cos_table.size(-1)) if cos_table.dim() > 2 else cos_table
            sin_v = sin_table.reshape(-1, sin_table.size(-1)) if sin_table.dim() > 2 else sin_table
            # RoPE rows are request-shaped; absolute positions cannot index them again.
            cos_sel = cos_v.to(q_idx.dtype)
            sin_sel = sin_v.to(q_idx.dtype)
            # npu_inplace_partial_rotary_mul (interleave mode) expects cos/sin
            # [M, rope_dim] in C++ interleaved format: freqs.repeat_interleave(2)
            # (rotary_embedding_util.cpp:135-137). The half-dim cos/sin must be
            # repeat_interleave'd to full rope_dim. Local fix only -- do NOT change
            # the global DeepseekYarnRotaryEmbedding cache (the attention main path
            # uses _interleave_rope_with which consumes half-dim).
            if cos_sel.size(-1) * 2 == self.rope_dim:
                cos_sel = cos_sel.repeat_interleave(2, dim=-1).contiguous()
                sin_sel = sin_sel.repeat_interleave(2, dim=-1).contiguous()
            elif cos_sel.size(-1) != self.rope_dim:
                raise RuntimeError(f"QRoPE cos/sin dim mismatch: cos={cos_sel.shape}, rope_dim={self.rope_dim}")
            # In-place partial RoPE: modifies q_idx[...rope_start_dim:rope_dim]
            # via aclnnInplacePartialRotaryMul (interleave mode).
            kernels.npu_inplace_partial_rotary_mul(q_idx, cos_sel, sin_sel, rope_start_dim, self.rope_dim)
        # --- Hadamard rotation on q (C++ 423-424). ---
        hadamard = self._get_hadamard(device)
        q_idx = _rotate_hadamard(q_idx, hadamard, self.hadamard_scale)
        # --- build_weights(hidden) (C++ 337-340, 456). ---
        softmax_mul = (self.head_dim**-0.5) * (self.n_head**-0.5)
        weights = self.weights_proj(hidden) * softmax_mul
        # --- Rebuild index cache: compress_kv -> Hadamard -> quant -> scatter. ---
        kv = self._indexer_compress_kv(
            kv_hidden if kv_hidden is not None else hidden,
            layer_cache,
            dsa,
            mapping,
            layer_id,
        )
        if kv is not None and kv.numel() > 0:
            kv = _rotate_hadamard(kv, hadamard, self.hadamard_scale)
            kv_quant, kv_scale = kernels.dynamic_quant(kv)
            kv_scale = kv_scale.unsqueeze(-1).to(torch.float16)
            # Scatter kv_quant -> index_cache, kv_scale -> indexer_scale, by slot.
            slot = _get_layer_cache_tensor(dsa.slot_mappings, layer_id, mapping.index_cache_idx)
            if slot is not None and slot.numel() > 0:
                _scatter_by_slot(index_cache, slot, kv_quant)
                if layer_cache.indexer_scale is not None:
                    _scatter_by_slot(layer_cache.indexer_scale, slot, kv_scale)
        # --- dynamic_quant_int8(q) -> q_quant (int8), q_scale (float16). ---
        q_quant, q_scale = kernels.dynamic_quant(q_idx)
        q_scale = q_scale.to(torch.float16)
        # key_dequant_scale = indexer_scale (written above), else ones fallback.
        key_dequant_scale = layer_cache.indexer_scale
        if key_dequant_scale is None or key_dequant_scale.numel() == 0:
            scale_sizes = list(index_cache.shape)
            scale_sizes[-1] = 1
            key_dequant_scale = torch.ones(scale_sizes, dtype=torch.float16, device=device)
        block_table = _get_layer_cache_tensor(dsa.block_tables, layer_id, mapping.index_cache_idx)
        query_seq_lens = dsa.actual_seq_lengths_query
        if query_seq_lens.dim() > 0 and query_seq_lens.size(0) > 1:
            query_seq_lens = query_seq_lens[1:]
        key_seq_lens = dsa.actual_seq_lengths_kv
        qli_metadata = dsa.qli_metadata
        # C++ packs the current forward's DSA metadata onto the runtime device
        # before building and invoking QLI. Python follows the same ownership
        # contract in DsaAttentionBackend.prepare_dsa_metadata_for_forward();
        # do not create per-call copies here because they hide lifecycle bugs.
        for name, tensor in (
            ("query_seq_lens", query_seq_lens),
            ("key_seq_lens", key_seq_lens),
            ("block_table", block_table),
            ("qli_metadata", qli_metadata),
        ):
            if tensor is None or tensor.numel() == 0:
                raise RuntimeError(f"QLI {name} must be defined and non-empty")
            if tensor.device != device:
                raise RuntimeError(f"QLI {name} must be on {device}, got {tensor.device}")
        topk = kernels.quant_lightning_indexer(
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

    def _get_hadamard(self, device: torch.device) -> torch.Tensor:
        """Build (or cache) the Sylvester Hadamard matrix for head_dim.

        Mirrors C++ ``create_hadamard_matrix`` (index_head_dim_padded = next
        pow2 >= head_dim, normalize=False). Cached on the module.
        """
        cached = getattr(self, "_hadamard_matrix", None)
        if cached is not None and cached.device == device:
            return cached
        n = 1
        while n < self.head_dim:
            n <<= 1
        mat = torch.ones((1, 1), dtype=self.dtype, device=device)
        m = 1
        while m < n:
            top = torch.cat([mat, mat], 1)
            bottom = torch.cat([mat, -mat], 1)
            mat = torch.cat([top, bottom], 0)
            m <<= 1
        self._hadamard_matrix = mat
        return mat

    def _indexer_compress_kv(self, hidden, layer_cache, dsa, mapping, layer_id):
        """Run the compressor against the index-cache states (not cmp_kv).

        Mirrors C++ ``select_qli``'s ``compress_kv(kv_source, ...,
        &indexer_states, &indexer_block_tables, c4_cos, c4_sin, ...)``. Uses
        ``compress_index_kv_state`` / ``compress_index_score_state`` + the
        index-cache block tables, distinct from the cmp_kv compressor callback.
        """
        # The indexer owns different weights and cache state from the attention
        # compressor. Only the common kernel preparation and invocation is shared.
        return _compress_kv(
            hidden,
            kv_state=layer_cache.compress_index_kv_state,
            score_state=layer_cache.compress_index_score_state,
            dsa=dsa,
            layer_id=layer_id,
            kv_cache_idx=mapping.index_kv_state_cache_idx,
            score_cache_idx=mapping.index_score_state_cache_idx,
            compress_ratio=4,
            rope_head_dim=self.cfg.qk_rope_head_dim,
            wkv=self._compressor_wkv_bf16,
            wgate=self._compressor_wgate_bf16,
            ape=self.compressor_ape,
            norm_weight=self._compressor_norm_bf16,
            norm_eps=self.cfg.rms_norm_eps,
        )


def _rotate_hadamard(x: torch.Tensor, hadamard: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply the Hadamard transform to the last dim of ``x``.

    Faithful port of C++ ``rotate_activation_with_hadamard`` ->
    ``hadamard_transform_ref`` (deepseek_v4_indexer.cpp:61-87): pad the last
    dim to ``hadamard.size(0)`` (next pow2), matmul, slice back, scale.
    """
    if hadamard is None or hadamard.numel() == 0:
        return x
    dim = x.size(-1)
    x2d = x.reshape(-1, dim)
    if x2d.dtype != hadamard.dtype:
        raise RuntimeError(f"Hadamard dtype must match input: {hadamard.dtype} != {x2d.dtype}")
    dim_padded = hadamard.size(0)
    if dim != dim_padded:
        x2d = torch.nn.functional.pad(x2d, (0, dim_padded - dim))
    out = torch.nn.functional.linear(x2d, hadamard)
    out = out[:, :dim]
    out = out.reshape(x.shape)
    if scale != 1.0:
        out = out * scale
    return out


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
        dtype: torch.dtype,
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
        self.n_hash_layers = cfg.n_hash_layers
        self.hash_layer = 0 <= layer_id < cfg.n_hash_layers
        self.scoring_func = cfg.scoring_func
        # EP: each rank holds num_experts_per_rank experts (not all).
        # Mirrors C++ FusedMoEImpl (fused_moe.cpp:420-421).
        # Use ep_size/ep_rank from config dict (set by PyCausalLM::build_config_dict).
        ep_size = cfg.ep_size if cfg.ep_size > 0 else cfg.tp_size
        ep_rank = cfg.ep_rank if cfg.ep_size > 0 else cfg.tp_rank
        # Attention TP and MoE TP are independent under orthogonal CP. C++
        # exposes both process groups; deriving MoE TP from attention TP makes
        # cp=2, ep=8 fail at construction time (attention TP=4, MoE TP=1).
        self.moe_tp_size = cfg.moe_tp_size
        self.moe_tp_rank = cfg.moe_tp_rank
        self.dp_size = cfg.dp_size
        self.dp_rank = cfg.dp_rank
        self.num_experts_per_rank = self.num_total_experts // ep_size
        self.start_expert_id = ep_rank * self.num_experts_per_rank
        inter_local = cfg.moe_intermediate_size // self.moe_tp_size
        self.inter_local = inter_local
        # DSV4 Flash checkpoints use W4A8_DYNAMIC routed experts.  The packed
        # storage shape is discovered from the checkpoint in load_weights;
        # keep expert tensors empty until then to avoid allocating the W8A8
        # fallback shape for all 43 layers.
        self.w4a8_dynamic = False
        self._fused_mc2_group = (
            fused_mc2_group
            if fused_mc2_group
            and device.type == "npu"
            and dtype == torch.bfloat16
            and self.moe_tp_size == 1
            and ep_size > 1
            and ep_size == cfg.dp_size * cfg.tp_size
            and not self.hash_layer
            and torch.npu.get_device_name(device).startswith("Ascend910_93")
            else ""
        )
        self.mc2_dispatch_row_limit: int | None = None
        self._dispatch_scales: tuple[torch.Tensor, torch.Tensor] | None = None

        # Gate weight [n_total_experts, hidden] float32 (replicated, not sharded).
        self.gate = nn.Linear(cfg.hidden_size, cfg.n_routed_experts, bias=False, dtype=torch.float32, device=device)
        # Hash table for hash layers [vocab, topk] int32 (None for non-hash).
        if self.hash_layer:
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

        # Expert weights — EP sharded: each rank holds num_experts_per_rank experts
        # (not all n_routed_experts). Mirrors C++ FusedMoEImpl (fused_moe.cpp:605-624).
        nepr = self.num_experts_per_rank
        self.experts_w13 = nn.Parameter(torch.empty(0, dtype=torch.int8, device=device), requires_grad=False)
        self.experts_w2 = nn.Parameter(torch.empty(0, dtype=torch.int8, device=device), requires_grad=False)
        self.register_buffer("experts_w13_scale", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w13_scale_second", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w13_offset", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer(
            "experts_w2_scale",
            torch.empty(0, dtype=torch.bfloat16 if dtype == torch.bfloat16 else torch.float32, device=device),
        )
        self.register_buffer("experts_w2_scale_second", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w2_offset", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w13_scale_bias", torch.empty(0, dtype=torch.float32, device=device))
        self.register_buffer("experts_w2_scale_bias", torch.empty(0, dtype=torch.float32, device=device))

        # Shared expert uses the orthogonal MoE TP group, matching C++
        # FusedMoEImpl. skip_tp_reduce keeps collective ordering in this class.
        shared_cfg = replace(cfg, tp_size=self.moe_tp_size, tp_rank=self.moe_tp_rank)
        self.shared_experts = DeepseekV3MLP(
            shared_cfg,
            cfg.moe_intermediate_size * cfg.n_shared_experts,
            dtype,
            device,
            skip_tp_reduce=True,
            swiglu_limit=cfg.swiglu_limit,
        )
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
                weight = torch_npu.npu_format_cast(weight.transpose(1, 2).contiguous(), 29)
                return weight.view(torch.int32).contiguous()

            def _scale(scale: torch.Tensor, scale_second: torch.Tensor | None) -> torch.Tensor:
                transposed = scale.transpose(1, 2).contiguous()
                if scale_second is not None and scale_second.numel() > 0:
                    groups = scale_second.transpose(1, 2).contiguous()
                    groups = groups.reshape(transposed.size(0), -1, transposed.size(2))
                    # C++ process_scale uses at::kHalf for the intermediate
                    # product before reinterpreting the FP32 bits.
                    transposed = (transposed.float() * groups.float()).to(torch.float16).float()
                # Native preprocessing bit-casts FP32 bits into int64 slots;
                # doing the reinterpretation on CPU avoids backend-specific
                # restrictions on view(dtype) for NPU tensors.
                cpu = transposed.to("cpu")
                # Match fp32_bits_to_int64_tensor: zero-extend the raw
                # uint32 payload into an int64 slot (avoid sign extension).
                bits = cpu.view(torch.int32).to(torch.int64)
                bits = bits & 0xFFFFFFFF
                return bits.to(scale.device).contiguous()

            self.experts_w13.data = _pack(self.experts_w13)
            self.experts_w2.data = _pack(self.experts_w2)
            if self.experts_w13.device.type == "npu":
                torch.npu.synchronize(self.experts_w13.device)
            self.experts_w13_scale.data = _scale(self.experts_w13_scale, self.experts_w13_scale_second)
            self.experts_w2_scale.data = _scale(self.experts_w2_scale, self.experts_w2_scale_second)
            self.experts_w13_scale_bias.data = self.experts_w13_scale_bias.transpose(1, 2).contiguous().sum(1)
            self.experts_w2_scale_bias.data = self.experts_w2_scale_bias.transpose(1, 2).contiguous().sum(1)
        else:
            if not self.pretranspose_w8a8_weights:
                self.experts_w13.data = self.experts_w13.data.transpose(1, 2).contiguous()
                self.experts_w2.data = self.experts_w2.data.transpose(1, 2).contiguous()
            self.experts_w13_scale.data = self.experts_w13_scale.data.squeeze(-1).contiguous()
            scale_dtype = torch.bfloat16 if self.shared_expert_gate.weight.dtype == torch.bfloat16 else torch.float32
            self.experts_w2_scale.data = self.experts_w2_scale.data.squeeze(-1).to(scale_dtype).contiguous()
            if self._fused_mc2_group:
                self._prepare_fused_mc2()
        self.shared_experts.gate_up_proj.process_weights_after_loading()
        self.shared_experts.down_proj.process_weights_after_loading()

    def _prepare_fused_mc2(self) -> None:
        if not has_dispatch_ffn_combine():
            raise RuntimeError("Fused MC2 requires the DispatchFFNCombine NPU operator")
        self.mc2_dispatch_row_limit = _dispatch_ffn_combine_row_limit(self.cfg.hidden_size, self.topk)
        # GroupedMatmul and DispatchFFNCombine consume the same logical weight
        # layout in NZ format. Keep only one expert bank for prefill and decode.
        self.experts_w13.data = torch_npu.npu_format_cast(self.experts_w13, 29)
        self.experts_w2.data = torch_npu.npu_format_cast(self.experts_w2, 29)
        self._dispatch_scales = (
            self.experts_w13_scale.float().cpu().view(torch.int32).to(torch.int64).to(self.experts_w13.device),
            self.experts_w2_scale.float().cpu().view(torch.int32).to(torch.int64).to(self.experts_w2.device),
        )

    def _forward_fused_mc2(
        self,
        hidden: torch.Tensor,
        scales: tuple[torch.Tensor, torch.Tensor],
        input_norm: nn.Module | None = None,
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
        topk_weights, topk_idx = self._route_tokens(router_input, None)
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
        )

    def _is_fused_mc2_prefill(self) -> bool:
        if self.cfg.model_type != "deepseek_v41" or self.hash_layer:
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
            return self._forward_fused_mc2(hidden, self._dispatch_scales, input_norm)
        if input_norm is not None:
            hidden = input_norm(hidden)
        local_tokens = hidden.shape[0]
        hidden, scatter_state = dp_gather_tokens(hidden, self.dp_size, self.dp_rank)

        # Prepare input_ids: reshape to 1D + move to hidden's device (C++ :202-216).
        # Hash-routing token IDs must use the same gathered layout as hidden rows.
        gate_input_ids = None
        if self.hash_layer and input_ids is not None and input_ids.numel() > 0:
            flat_ids = input_ids.reshape(-1).to(hidden.device)
            token_count = flat_ids.size(0)
            if token_count == local_tokens:
                ids_for_gate = flat_ids
            elif token_count > 0 and local_tokens % token_count == 0:
                repeat_factor = local_tokens // token_count
                ids_for_gate = flat_ids.repeat_interleave(repeat_factor)
            else:
                ids_for_gate = None
            if ids_for_gate is not None:
                gate_input_ids, _ = dp_gather_tokens(ids_for_gate, self.dp_size, self.dp_rank)

        topk_weights, topk_idx = self._route_tokens(hidden, gate_input_ids)

        # 2) EP: zero out non-local expert weights (C++ fused_moe.cpp:843-850).
        ep_size = self.cfg.ep_size if self.cfg.ep_size > 0 else self.cfg.tp_size
        if ep_size > 1:
            local_mask = (topk_idx >= self.start_expert_id) & (
                topk_idx < self.start_expert_id + self.num_experts_per_rank
            )
            topk_weights = topk_weights * local_mask.to(topk_weights.dtype)

        # 3) Expert computation with pre-selected routing (EP-sharded).
        if self.w4a8_dynamic:
            # W4A8_DYNAMIC uses the same two grouped GEMMs as C++
            # forward_expert: W4 GMM1 -> SwiGLU -> dynamic int8 -> W4 GMM2.
            sorted_hidden, expanded_row_idx, group_list, per_token = moe_init_routing_v2(
                hidden,
                topk_idx.to(torch.int32),
                scale=None,
                active_num=hidden.size(0) * topk_idx.size(-1),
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
            # Match xllm::layer::Activation::swiglu_with_clamp: perform
            # clamp/SILU/multiply in FP32, then cast back to GEMM1 dtype.
            activation_dtype = gemm1.dtype
            gate = gate.float()
            up = up.float()
            limit = self.cfg.swiglu_limit
            if 0.0 < limit < 1_000_000.0:
                gate = gate.clamp_max(limit)
                up = up.clamp(min=-limit, max=limit)
            silu = F.silu if in_acl_graph() else torch_npu.npu_silu
            act = (silu(gate) * up).to(activation_dtype)
            # C++ FusedMoE normalizes the fused SwiGLU result to the dtype
            # accepted by dynamic_quant before producing the W4A8 GEMM2
            # activation scale. Keep this explicit so the Python path does
            # not depend on the backend's implicit promotion rules.
            if act.dtype != torch.bfloat16:
                act = act.to(torch.bfloat16)
            act_i8, act_scale = kernels.dynamic_quant(act)
            gemm2 = grouped_matmul(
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
            local_mask = (topk_idx >= self.start_expert_id) & (
                topk_idx < self.start_expert_id + self.num_experts_per_rank
            )
            routed_out = moe_token_unpermute(
                permuted_tokens=gemm2,
                sorted_indices=expanded_row_idx.abs(),
                probs=(topk_weights * local_mask).to(gemm2.dtype),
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
                self.experts_w13_offset,
                self.experts_w2_offset,
                self.num_total_experts,
                self.start_expert_id,
                self.num_experts_per_rank,
                self.cfg.swiglu_limit,
            )
        # 4) Shared experts + C++-ordered TP/EP reductions.
        output = self._reduce_moe_outputs(routed_out, self._shared_output(hidden))
        return scatter_state.scatter(output)

    def _route_tokens(
        self, hidden: torch.Tensor, gate_input_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_input = hidden.to(torch.float32)
        logits = self.gate(gate_input)
        norm_type = {"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2}.get(self.scoring_func, 2)
        renorm = 0 if norm_type == 2 else 1

        if self.hash_layer and hasattr(self, "tid2eid") and gate_input_ids is not None:
            topk_weights, topk_idx, _ = kernels.moe_gating_top_k_hash(
                x=logits,
                k=self.topk,
                bias=None,
                input_ids=gate_input_ids,
                tid2eid=self.tid2eid,
                k_group=1,
                group_count=1,
                routed_scaling_factor=self.routed_scaling,
                eps=1e-20,
                group_select_mode=1,
                renorm=renorm,
                norm_type=norm_type,
                out_flag=False,
            )
        elif self.hash_layer:
            raise RuntimeError("DeepSeek-V4 hash gate requires input_ids for routing")
        else:
            bias = getattr(self, "e_score_correction_bias", None)
            topk_weights, topk_idx, _ = kernels.moe_gating_top_k_hash(
                x=logits,
                k=self.topk,
                bias=bias,
                input_ids=None,
                tid2eid=None,
                k_group=1,
                group_count=1,
                routed_scaling_factor=self.routed_scaling,
                eps=1e-20,
                group_select_mode=1,
                renorm=renorm,
                norm_type=norm_type,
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

        out = routed_out + shared_out
        if self.moe_tp_size > 1:
            # EP1: routed and shared partials can be combined before one
            # reduction, matching C++'s reduce(a + b) fast path.
            distributed.moe_tp_all_reduce(out)
        return out


# ---------------------------------------------------------------------------
# Decoder layer + model
# ---------------------------------------------------------------------------


def _hc_head_merge(
    hidden: torch.Tensor,
    hc_head_fn: torch.Tensor,
    hc_head_base: torch.Tensor,
    hc_head_scale: torch.Tensor,
    rms_norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Merge HyperConnection streams with the shared target/draft algorithm."""
    hidden_float = hidden.to(torch.float32)
    flattened = hidden_float.flatten(-2, -1)
    reciprocal_rms = torch.rsqrt(flattened.pow(2).mean(-1, keepdim=True) + rms_norm_eps)
    mixes = torch.matmul(flattened, hc_head_fn.transpose(0, 1))
    weights = torch.sigmoid(mixes * reciprocal_rms * hc_head_scale + hc_head_base)
    weights = weights + hc_eps
    return (weights.unsqueeze(-1) * hidden_float).sum(-2).to(hidden.dtype)


class DeepseekV4DecoderLayer(nn.Module):
    """DeepSeek-V4 decoder layer: HyperConnection(attn) + HyperConnection(ffn)."""

    def __init__(
        self,
        cfg: DeepseekV4Config,
        layer_id: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hc = DeepseekV4HyperConnection(cfg, dtype, device)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.self_attn = DeepseekV4Attention(cfg, layer_id, dtype, device)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        # Dense vs MoE by first_k_dense_replace / moe_layer_freq.
        is_dense = (layer_id < cfg.first_k_dense_replace) or (
            cfg.moe_layer_freq > 1 and layer_id % cfg.moe_layer_freq != 0
        )
        if is_dense:
            self.mlp = DeepseekV3MLP(
                cfg,
                cfg.moe_intermediate_size,
                dtype,
                device,
                swiglu_limit=cfg.swiglu_limit,
            )
        else:
            self.mlp = DeepseekV4MoE(cfg, layer_id, dtype, device)

    def write_context_kv(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        swa_cache: torch.Tensor,
    ) -> None:
        self.self_attn.write_context_kv(
            hidden,
            cos,
            sin,
            slot_mapping,
            swa_cache,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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
        attn_output = self.self_attn(attn_input, positions, cos_sin_cache)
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
        if cp_ctx is not None and cp_ctx.enabled():
            # Gather CP query rows before MoE so every expert collective sees the same token set.
            ffn_input = cp_ctx.gather_restore(ffn_input)
        ffn_output = self.mlp(ffn_input, input_ids) if isinstance(self.mlp, DeepseekV4MoE) else self.mlp(ffn_input)
        if cp_ctx is not None and cp_ctx.enabled():
            # Restore CP-local rows before combining with the local residual and gates.
            ffn_output = cp_ctx.shard_rows(ffn_output)
        hidden = self.hc.hc_post(ffn_output, residual_ffn, post_ffn, comb_ffn)
        # Native C++ resets its optional residual at the start of every layer.
        return hidden, None


def _build_rotary_tables(
    cfg: DeepseekV4Config,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[DeepseekV4RotaryEmbedding, DeepseekV4RotaryEmbedding, DeepseekV4RotaryEmbedding]:
    # Match the native loader's fallback to max_position_embeddings for the
    # original context length, rather than the nested rope_scaling value.
    # Compressed caches use compress_rope_theta and no mscale amplitude,
    # matching the native C4/C128 cache groups.
    rotary, compress_rotary_c4, compress_rotary_c128 = (
        DeepseekV4RotaryEmbedding(
            cfg.qk_rope_head_dim,
            cfg.max_position_embeddings,
            cfg.rope_scaling_factor,
            theta,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
            cfg.max_position_embeddings,
            dtype=dtype,
            device=device,
        )
        for theta in (cfg.rope_theta, cfg.compress_rope_theta, cfg.compress_rope_theta)
    )
    return rotary, compress_rotary_c4, compress_rotary_c128


class _DeepseekV4ForwardSetup:
    rotary: DeepseekV4RotaryEmbedding
    compress_rotary_c4: DeepseekV4RotaryEmbedding
    compress_rotary_c128: DeepseekV4RotaryEmbedding

    def _prepare_dsa_forward(self, backend: Any, metadata: Any, positions: torch.Tensor) -> None:
        graph_mode = bool(getattr(metadata, "dsa_graph_mode", False))
        if graph_mode and getattr(metadata, "dsa_metadata", None) is not None:
            return
        prepare_dsa = getattr(backend, "prepare_dsa_metadata_for_forward", None)
        if prepare_dsa is None:
            raise RuntimeError(f"{type(self).__name__} requires a CSA backend")
        backend.reset_forward(metadata)
        metadata.dsa_graph_mode = graph_mode
        metadata.dsa_positions = positions
        metadata.dsa_cos_sin = self.rotary.cos_sin_cache
        metadata.dsa_c4_cos_sin = self.compress_rotary_c4.cos_sin_cache
        metadata.dsa_c128_cos_sin = self.compress_rotary_c128.cos_sin_cache
        prepare_dsa(metadata)

    def _build_cp_context(self, backend: Any, metadata: Any, positions: torch.Tensor) -> DeepseekV4CpContext | None:
        if (
            getattr(metadata, "is_dummy", False)
            or getattr(metadata, "is_target_verify", False)
            or not (metadata.is_prefill or metadata.is_chunked_prefill)
        ):
            return None
        q_seq_lens = getattr(metadata, "q_seq_lens_host", None)
        kv_seq_lens = metadata.kv_seq_lens_host
        if self.cfg.cp_size <= 1 or q_seq_lens is None or q_seq_lens.numel() == 0:
            return None
        cp_ctx = build_deepseek_v4_cp_context(
            self.cfg.cp_size,
            self.cfg.cp_rank,
            q_seq_lens.cpu().tolist(),
            kv_seq_lens.cpu().tolist(),
            positions,
        )
        if cp_ctx.enabled():
            cp_ctx.set_global_rope_cache(1, self.rotary.cos_sin_cache)
            cp_ctx.set_global_rope_cache(4, self.compress_rotary_c4.cos_sin_cache)
            cp_ctx.set_global_rope_cache(128, self.compress_rotary_c128.cos_sin_cache)
            dsa = getattr(metadata, "dsa_metadata", None)
            global_rope_by_ratio = getattr(dsa, "input_rope_by_ratio", {})
            for ratio in (1, 4, 128):
                pair = global_rope_by_ratio.get(ratio)
                if pair is not None:
                    cp_ctx.set_global_rope_pair(ratio, pair)
            backend.localize_dsa_metadata_for_cp(cp_ctx, metadata)
        return cp_ctx


class DeepseekV4Model(_DeepseekV4ForwardSetup, nn.Module):
    """DeepSeek-V4 transformer body."""

    def __init__(self, cfg: DeepseekV4Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        tp = cfg.tp_size
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // tp, tp, dtype=dtype, device=device
        )
        self.layers = nn.ModuleList([DeepseekV4DecoderLayer(cfg, i, dtype, device) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        # Model-level HyperConnection head: merges the hc_mult residual streams
        # back into a single hidden vector before the final norm. Unlike the
        # per-layer hc_pre (which uses mix_hc=(2+mult)*mult), the head uses a
        # plain [hc_mult, hc_dim] hc_fn + [hc_mult] base + [1] scale.
        hc_dim = cfg.hc_mult * cfg.hidden_size
        self.hc_head_fn = nn.Parameter(torch.empty(cfg.hc_mult, hc_dim, dtype=torch.float32, device=device))
        self.hc_head_base = nn.Parameter(torch.empty(cfg.hc_mult, dtype=torch.float32, device=device))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32, device=device))
        self.rotary, self.compress_rotary_c4, self.compress_rotary_c128 = _build_rotary_tables(cfg, dtype, device)
        self.aux_hidden_capture = AuxHiddenCapture(
            cfg.layers_to_capture,
            transform=lambda hidden: hidden.mean(dim=1) if hidden.dim() == 3 else hidden,
        )

    def _hc_head(self, x: torch.Tensor) -> torch.Tensor:
        """Final HyperConnection head.

        Matches C++ DeepseekV4ModelImpl::hc_head: this final merge is not the
        per-layer Sinkhorn hc_pre kernel. Its checkpoint weights have shapes
        hc_head_fn=[hc_mult, hc_mult*hidden], hc_head_base=[hc_mult], and
        hc_head_scale=[1].
        """
        return _hc_head_merge(
            x,
            self.hc_head_fn,
            self.hc_head_base,
            self.hc_head_scale,
            self.cfg.rms_norm_eps,
            self.cfg.hc_eps,
        )

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embed_tokens(input_ids)
        positions = positions.to(torch.int64).contiguous()
        cos_sin_cache = self.rotary.cos_sin_cache
        context = get_forward_context()
        backend = context.attention_backend
        metadata = context.metadata
        self._prepare_dsa_forward(backend, metadata, positions)
        cp_ctx = self._build_cp_context(backend, metadata, positions)
        # Expand hidden into hc_mult parallel residual streams for the
        # HyperConnection decoder layers (C++ flat_hc does this reshape).
        if cp_ctx is not None and cp_ctx.enabled():
            # Queries use CP-local rows; MoE token IDs retain global order.
            hidden = cp_ctx.shard_rows(hidden)
            positions = cp_ctx.local_positions
        aux_hidden_buffer = self.aux_hidden_capture.create_buffer(hidden)
        hidden = hidden.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
        residual: torch.Tensor | None = None
        select_layer_rope = getattr(backend, "select_dsa_layer_rope", None)
        if self.layers and select_layer_rope is None:
            raise RuntimeError("DeepSeek-V4 requires select_dsa_layer_rope")
        for layer_id, layer in enumerate(self.layers):
            compress_ratio = self.cfg.compress_ratios[layer_id] if layer_id < len(self.cfg.compress_ratios) else 1
            if compress_ratio == 4:
                layer_cos_sin_cache = self.compress_rotary_c4.cos_sin_cache
            elif compress_ratio == 128:
                layer_cos_sin_cache = self.compress_rotary_c128.cos_sin_cache
            else:
                layer_cos_sin_cache = cos_sin_cache
            # The C++ model updates DSAMetadata::cos/sin for every layer before
            # entering the decoder. Layer 2 is the first C4 layer and must not
            # reuse the ratio-1 RoPE table selected during metadata preparation.
            select_layer_rope(layer_id, layer_cos_sin_cache, metadata)
            hidden, residual = layer(
                hidden,
                residual,
                positions,
                layer_cos_sin_cache,
                input_ids,
            )
            self.aux_hidden_capture.capture_layer(layer_id, hidden, None, aux_hidden_buffer)
            record_layer_event(layer_id)
        if cp_ctx is not None and cp_ctx.enabled():
            hidden = cp_ctx.gather_restore(hidden)
            if aux_hidden_buffer is not None:
                aux_hidden_buffer = cp_ctx.gather_restore(aux_hidden_buffer)
        if aux_hidden_buffer is None and self.cfg.capture_pre_hc_head:
            aux_hidden_buffer = hidden.flatten(1)
        # hc_head: merge the hc_mult streams back into a single hidden vector.
        merged = self._hc_head(residual if residual is not None else hidden)
        hidden = self.norm(merged, None)
        return self.aux_hidden_capture.finalize(hidden, aux_hidden_buffer)


class DeepseekV4ForCausalLM(PyModelBase):
    """DeepSeek-V4 causal LM driven by the C++ PyCausalLM bridge."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.cfg = DeepseekV4Config.from_dict(config)
        dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype"))
        device = torch.device(config.get("device", "npu:0"))
        self.model = DeepseekV4Model(self.cfg, dtype, device)
        tp = self.cfg.tp_size
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=dtype,
            device=device,
        )

    def _load_dsv4_attention(
        self,
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
        parameter_prefix: str,
        layer_id: int,
        w8a8_loader: Callable[..., None] | None = None,
    ) -> DeepseekV4Attention:
        """Resolve and load one attention block from a supported checkpoint layout."""
        if w8a8_loader is None:
            w8a8_loader = partial(
                loader.load_projection,
                suffixes=("weight", "weight_scale", "weight_offset"),
            )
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

        attention = self.model.layers[layer_id].self_attn
        attention_parameter_prefix = parameter_prefix + "self_attn."
        w8a8_loader(
            attention_prefix + "wq_a",
            attention_parameter_prefix + "q_a_proj",
            shard_dims=None,
        )
        w8a8_loader(
            attention_prefix + "wq_b",
            attention_parameter_prefix + "q_b_proj",
            shard_dims={"weight": 0, "weight_scale": 0, "weight_offset": 0},
        )
        w8a8_loader(
            attention_prefix + "wkv",
            attention_parameter_prefix + "kv_proj",
            shard_dims=None,
        )

        loader.copy_in(
            attention_parameter_prefix + "o_a_proj.weight",
            loader.shard(loader.get_tensor(attention_prefix + "wo_a.weight"), dim=0),
        )
        loader.copy_in(
            attention_parameter_prefix + "o_b_proj.weight",
            loader.shard(loader.get_tensor(attention_prefix + "wo_b.weight"), dim=1),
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
                shard_size = self.cfg.n_heads // self.cfg.tp_size
                sink = sink.narrow(0, self.cfg.tp_rank * shard_size, shard_size)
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
        if attention.indexer is not None and loader.has(attention_prefix + "indexer.wq_b.weight"):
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
                (
                    attention_prefix + "indexer.compressor.",
                    attention_prefix + "indexer.compress.",
                ),
                attention_parameter_prefix + "indexer.compressor_",
                f"DeepSeek-V4 indexer compressor weights not found under {attention_prefix}indexer",
            )
        if hasattr(attention, "cmp_wkv"):
            self._load_dsv4_compressor(
                loader,
                (
                    attention_prefix + "compressor.",
                    attention_prefix + "compress.",
                ),
                attention_parameter_prefix + "cmp_",
                f"DeepSeek-V4 attention compressor weights not found under {attention_prefix}",
            )
        return attention

    def _load_dsv4_decoder_layer(
        self,
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
        parameter_prefix: str,
        layer_id: int,
        *,
        description: str = "DeepSeek-V4",
        w8a8_loader: Callable[..., None] | None = None,
    ) -> None:
        attention = self._load_dsv4_attention(
            loader,
            checkpoint_prefix=checkpoint_prefix,
            parameter_prefix=parameter_prefix,
            layer_id=layer_id,
            w8a8_loader=w8a8_loader,
        )
        attention.process_weights_after_loading()

        mlp = self.model.layers[layer_id].mlp
        if hasattr(mlp, "experts_w13"):
            moe_prefix = _resolve_dsv4_moe_prefix(loader, checkpoint_prefix, description)
            self._load_dsv4_moe(mlp, loader, checkpoint_prefix, parameter_prefix, layer_id, moe_prefix)
            mlp.process_weights_after_loading()
        else:
            self._load_dsv4_dense_mlp(loader, checkpoint_prefix, parameter_prefix, mlp)

    def load_weights(self, state_dicts, tp_rank: int, tp_size: int) -> None:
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

        # --- Embedding (checkpoint: embed.weight). ---
        loader.copy_in(
            "model.embed_tokens.weight",
            loader.shard(loader.get_tensor("embed.weight"), dim=1),
        )

        # --- Per-layer weights (checkpoint: layers.N.<...>). ---
        for i in range(cfg.n_layers):
            ck = f"layers.{i}."  # checkpoint prefix
            pm = f"model.layers.{i}."  # parameter prefix
            self._load_dsv4_decoder_layer(loader, ck, pm, i)

        # --- Final norm + hc_head + lm_head. ---
        loader.copy_in("model.norm.weight", loader.get_tensor("norm.weight"))
        loader.copy_in("model.hc_head_fn", loader.get_tensor("hc_head_fn"))
        loader.copy_in("model.hc_head_base", loader.get_tensor("hc_head_base"))
        loader.copy_in("model.hc_head_scale", loader.get_tensor("hc_head_scale"))
        # Match LlmForCausalLMImplBase's non-tied output-head lookup order.
        assert loader.has("lm_head.weight"), "checkpoint output-head weight not found"
        loader.copy_shard("lm_head.weight", dim=0)

    @staticmethod
    def _load_dsv4_compressor(
        loader: W8A8WeightLoader,
        checkpoint_prefixes: Sequence[str],
        parameter_prefix: str,
        missing_message: str,
    ) -> None:
        """Resolve a compressor prefix and load its compatible aliases."""
        checkpoint_prefix = _find_checkpoint_prefix(loader, checkpoint_prefixes, _DSV4_COMPRESSOR_PROBES)
        if checkpoint_prefix is None:
            raise KeyError(missing_message)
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

        for parameter_suffix, source_suffixes in _DSV4_COMPRESSOR_PARAMETER_ALIASES.items():
            source_key = _require_checkpoint_key(
                loader,
                tuple(checkpoint_prefix + suffix for suffix in source_suffixes),
                f"DeepSeek-V4 compressor {parameter_suffix}",
            )
            loader.copy_in(
                parameter_prefix + parameter_suffix,
                loader.get_tensor(source_key),
            )

    @staticmethod
    def _load_dsv4_dense_mlp(
        loader: W8A8WeightLoader,
        checkpoint_prefix: str,
        parameter_prefix: str,
        mlp: DeepseekV3MLP,
    ) -> None:
        """Load a dense W8A8 MLP using the key aliases accepted by C++."""
        source_prefix = next(
            (
                prefix
                for prefix in (checkpoint_prefix + "ffn.", checkpoint_prefix + "mlp.")
                if any(all(loader.has(prefix + name + ".weight") for name in names) for names in _DSV4_MLP_NAME_SCHEMES)
            ),
            None,
        )
        if source_prefix is None:
            raise KeyError(f"DeepSeek-V4 dense MLP weights not found under {checkpoint_prefix}")
        gate_name, up_name, down_name = _resolve_mlp_projection_names(loader, source_prefix)
        gate_up_prefix = parameter_prefix + "mlp.gate_up_proj."
        down_prefix = parameter_prefix + "mlp.down_proj."
        for suffix in ("weight", "weight_scale", "weight_offset"):
            gate = loader.shard(
                loader.get_tensor(source_prefix + gate_name + "." + suffix),
                dim=0,
            )
            up = loader.shard(
                loader.get_tensor(source_prefix + up_name + "." + suffix),
                dim=0,
            )
            loader.copy_in(gate_up_prefix + suffix, torch.cat([gate, up], dim=0))
            down = loader.get_tensor(source_prefix + down_name + "." + suffix)
            if suffix == "weight":
                down = loader.shard(down, dim=1)
            loader.copy_in(down_prefix + suffix, down)
        mlp.process_weights_after_loading()

    @staticmethod
    def _load_dsv4_moe_routing(
        loader: W8A8WeightLoader,
        gate_prefix: str,
        parameter_prefix: str,
        mlp: DeepseekV4MoE,
        layer_id: int,
    ) -> None:
        """Load the routed-expert gate and hash or score-correction metadata."""
        loader.copy_in(
            parameter_prefix + "mlp.gate.weight",
            loader.get_tensor(gate_prefix + "weight"),
        )
        if mlp.hash_layer:
            tid2eid_key = _require_checkpoint_key(
                loader,
                (
                    gate_prefix + "tid2eid",
                    gate_prefix + "tid2eid.weight",
                ),
                f"DeepSeek-V4 layer {layer_id} hash gate checkpoint tensor",
            )
            loader.copy_in(
                parameter_prefix + "mlp.tid2eid",
                loader.get_tensor(tid2eid_key),
            )
            return

        bias_key = _require_checkpoint_key(
            loader,
            (
                gate_prefix + "bias",
                gate_prefix + "e_score_correction_bias",
            ),
            f"DeepSeek-V4 layer {layer_id} non-hash gate checkpoint tensor",
        )
        loader.copy_in(
            parameter_prefix + "mlp.e_score_correction_bias",
            loader.get_tensor(bias_key),
        )

    @staticmethod
    def _load_dsv4_moe(
        mlp: DeepseekV4MoE,
        loader: W8A8WeightLoader,
        ck: str,
        pm: str,
        layer_id: int,
        source_prefix: str,
    ) -> None:
        cfg = mlp.cfg
        gate_prefix = _find_checkpoint_prefix(
            loader,
            (
                source_prefix + "gate.",
                ck + "gate.",
            ),
            ("weight",),
        )
        if gate_prefix is None:
            raise KeyError(f"DeepSeek-V4 layer {layer_id} routing gate weight not found")
        DeepseekV4ForCausalLM._load_dsv4_moe_routing(loader, gate_prefix, pm, mlp, layer_id)
        # Per-expert w1+w3 -> fused w13, w2 -> w2 (int8 + scale).
        # EP: only load local experts [start_expert_id, start_expert_id + num_experts_per_rank).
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
        w13_offset = mlp.get_buffer("experts_w13_offset")
        w2_offset = mlp.get_buffer("experts_w2_offset")
        w13_scale_bias = mlp.get_buffer("experts_w13_scale_bias")
        w2_scale_bias = mlp.get_buffer("experts_w2_scale_bias")

        def _shard_fused(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
            """Shard w1/w3 independently, matching LOAD_MOE_FUSED_WEIGHT."""
            if tp > 1:
                first = loader.shard(first, dim=0, world=tp, rank=tp_rank)
                second = loader.shard(second, dim=0, world=tp, rank=tp_rank)
            return torch.cat([first, second], dim=0)

        probe = source_prefix + f"experts.{start}."
        gate_name, up_name, down_name = _resolve_mlp_projection_names(loader, probe)
        probe_gate = loader.get_tensor(probe + gate_name + ".weight")
        if probe_gate.dtype != torch.int8 or probe_gate.dim() != 2 or probe_gate.shape[1] != cfg.hidden_size:
            raise ValueError(
                "DeepSeek-V4 expert gate weight must be a two-dimensional INT8 tensor "
                f"with input width {cfg.hidden_size}, got dtype={probe_gate.dtype}, "
                f"shape={tuple(probe_gate.shape)}"
            )
        if probe_gate.shape[0] == cfg.moe_intermediate_size:
            is_w4a8 = False
        elif cfg.moe_intermediate_size % 2 == 0 and probe_gate.shape[0] * 2 == cfg.moe_intermediate_size:
            is_w4a8 = True
        else:
            raise ValueError(
                "DeepSeek-V4 expert gate weight rows must match either W8A8 or packed W4A8 layout: "
                f"rows={probe_gate.shape[0]}, intermediate_size={cfg.moe_intermediate_size}"
            )
        if is_w4a8 and cfg.hidden_size % 2 != 0:
            raise ValueError(f"DeepSeek-V4 packed W4A8 requires an even hidden size, got {cfg.hidden_size}")
        mlp.w4a8_dynamic = is_w4a8
        pretranspose = not is_w4a8 and mlp.pretranspose_w8a8_weights
        device = w13.device
        if is_w4a8:
            w13.data = torch.empty(
                nepr, cfg.moe_intermediate_size // tp, cfg.hidden_size, dtype=torch.int8, device=device
            )
            w2.data = torch.empty(
                nepr, cfg.hidden_size // 2, cfg.moe_intermediate_size // tp, dtype=torch.int8, device=device
            )
            w13_scale.data = torch.empty(
                nepr, 2 * (cfg.moe_intermediate_size // tp), 1, dtype=torch.float32, device=device
            )
            w2_scale.data = torch.empty(nepr, cfg.hidden_size, 1, dtype=torch.float32, device=device)
            w13_offset.data = torch.empty_like(w13_scale)
            w2_offset.data = torch.empty_like(w2_scale)
            w13_scale_bias.data = torch.empty(
                nepr, 2 * (cfg.moe_intermediate_size // tp), 1, dtype=torch.float32, device=device
            )
            sb2 = _require_tensor(
                loader,
                probe + down_name + ".scale_bias",
                f"DeepSeek-V4 W4A8 expert {start} down scale bias",
            )
            if tp > 1:
                sb2 = loader.shard(sb2, dim=1, world=tp, rank=tp_rank)
            w2_scale_bias.data = torch.empty(nepr, *sb2.shape, dtype=torch.float32, device=device)
        else:
            inter_local = cfg.moe_intermediate_size // tp
            w13_dims = (2 * inter_local, cfg.hidden_size)
            w2_dims = (cfg.hidden_size, inter_local)
            if pretranspose:
                w13_dims = w13_dims[::-1]
                w2_dims = w2_dims[::-1]
            w13.data = torch.empty(nepr, *w13_dims, dtype=torch.int8, device=device)
            w2.data = torch.empty(nepr, *w2_dims, dtype=torch.int8, device=device)
            w13_scale.data = torch.empty(nepr, 2 * inter_local, 1, dtype=torch.float32, device=device)
            w2_scale.data = w2_scale.new_empty((nepr, cfg.hidden_size, 1))
            w13_offset.data = torch.zeros_like(w13_scale)
            w2_offset.data = torch.zeros_like(w2_scale, dtype=torch.float32)
        for local_idx in range(nepr):
            global_id = start + local_idx
            e = source_prefix + f"experts.{global_id}."
            gate_weight = probe_gate if local_idx == 0 else loader.get_tensor(e + gate_name + ".weight")
            up_weight = loader.get_tensor(e + up_name + ".weight")
            w2_j = loader.get_tensor(e + down_name + ".weight")
            packed_divisor = 2 if is_w4a8 else 1
            _require_shape(
                gate_weight,
                (cfg.moe_intermediate_size // packed_divisor, cfg.hidden_size),
                e + gate_name + ".weight",
            )
            _require_shape(
                up_weight,
                (cfg.moe_intermediate_size // packed_divisor, cfg.hidden_size),
                e + up_name + ".weight",
            )
            _require_shape(
                w2_j,
                (cfg.hidden_size // packed_divisor, cfg.moe_intermediate_size),
                e + down_name + ".weight",
            )
            if gate_weight.dtype != torch.int8 or up_weight.dtype != torch.int8 or w2_j.dtype != torch.int8:
                raise ValueError(f"DeepSeek-V4 expert weights under {e} must use INT8 storage")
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
            # Legacy exports can share the gate scale with the up projection.
            gate_scale = _require_tensor(
                loader,
                e + gate_name + ".weight_scale",
                f"DeepSeek-V4 expert {global_id} gate scale",
            )
            up_scale_key = (
                e + up_name + ".weight_scale"
                if loader.has(e + up_name + ".weight_scale")
                else e + gate_name + ".weight_scale"
            )
            s13 = _shard_fused(gate_scale, loader.get_tensor(up_scale_key))
            _require_shape(s13, tuple(w13_scale[local_idx].shape), f"{e}gate/up weight_scale")
            w13_scale[local_idx].copy_(s13)
            if is_w4a8:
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
                    _require_tensor(
                        loader,
                        e + gate_name + ".scale_bias",
                        f"DeepSeek-V4 W4A8 expert {global_id} gate scale bias",
                    ),
                    _require_tensor(
                        loader,
                        e + up_name + ".scale_bias",
                        f"DeepSeek-V4 W4A8 expert {global_id} up scale bias",
                    ),
                )
                _require_shape(sb13, tuple(w13_scale_bias[local_idx].shape), f"{e}gate/up scale_bias")
                w13_scale_bias[local_idx].copy_(sb13)
            down_scale_key = e + down_name + ".weight_scale"
            down_scale = _require_tensor(
                loader,
                down_scale_key,
                f"DeepSeek-V4 expert {global_id} down scale",
            )
            _require_shape(down_scale, tuple(w2_scale[local_idx].shape), down_scale_key)
            w2_scale[local_idx].copy_(down_scale)
            if is_w4a8:
                down_second_key = e + down_name + ".weight_scale_second"
                if loader.has(down_second_key):
                    s2_second = loader.get_tensor(down_second_key)
                    if tp > 1:
                        s2_second = loader.shard(s2_second, dim=1, world=tp, rank=tp_rank)
                    if w2_scale_second.numel() == 0:
                        w2_scale_second.data = torch.empty(nepr, *s2_second.shape, dtype=torch.float32, device=device)
                    w2_scale_second[local_idx].copy_(s2_second)
                down_bias_key = e + down_name + ".scale_bias"
                s2_bias = _require_tensor(
                    loader,
                    down_bias_key,
                    f"DeepSeek-V4 W4A8 expert {global_id} down scale bias",
                )
                if tp > 1:
                    s2_bias = loader.shard(s2_bias, dim=1, world=tp, rank=tp_rank)
                _require_shape(s2_bias, tuple(w2_scale_bias[local_idx].shape), down_bias_key)
                w2_scale_bias[local_idx].copy_(s2_bias)
        # Shared experts: checkpoint has w1/w2/w3 (W8A8 dynamic), fuse w1+w3 -> gate_up_proj.
        se = source_prefix + "shared_experts."
        shared_gate_keys = (
            source_prefix + "shared_expert_gate.weight",
            source_prefix + "shared_experts_gate.weight",
        )
        shared_gate_key = _find_checkpoint_key(loader, shared_gate_keys)
        if shared_gate_key is not None:
            loader.copy_in(
                pm + "mlp.shared_expert_gate.weight",
                loader.get_tensor(shared_gate_key),
            )
            mlp.shared_expert_gate_is_loaded = True
        if loader.has(se + "gate_proj.weight") or loader.has(se + "w1.weight"):
            shared_gate_name, shared_up_name, shared_down_name = _resolve_mlp_projection_names(loader, se)
            se_w1 = loader.get_tensor(se + shared_gate_name + ".weight")
            se_w3 = loader.get_tensor(se + shared_up_name + ".weight")
            se_w13 = _shard_fused(se_w1, se_w3)
            loader.copy_in(pm + "mlp.shared_experts.gate_up_proj.weight", se_w13)
            if loader.has(se + shared_gate_name + ".weight_scale"):
                s1 = loader.get_tensor(se + shared_gate_name + ".weight_scale")
                s3 = loader.get_tensor(se + shared_up_name + ".weight_scale")
                se_s13 = _shard_fused(s1, s3)
                loader.copy_in(pm + "mlp.shared_experts.gate_up_proj.weight_scale", se_s13[: se_w13.size(0)])
            if loader.has(se + shared_gate_name + ".weight_offset"):
                o1 = loader.get_tensor(se + shared_gate_name + ".weight_offset")
                o3 = loader.get_tensor(se + shared_up_name + ".weight_offset")
                loader.copy_in(
                    pm + "mlp.shared_experts.gate_up_proj.weight_offset", _shard_fused(o1, o3)[: se_w13.size(0)]
                )
            se_w2 = loader.get_tensor(se + shared_down_name + ".weight")
            if tp > 1:
                se_w2 = loader.shard(se_w2, dim=1, world=tp, rank=tp_rank)
            loader.copy_in(pm + "mlp.shared_experts.down_proj.weight", se_w2)
            if loader.has(se + shared_down_name + ".weight_scale"):
                loader.copy_in(
                    pm + "mlp.shared_experts.down_proj.weight_scale",
                    loader.get_tensor(se + shared_down_name + ".weight_scale"),
                )
            if loader.has(se + shared_down_name + ".weight_offset"):
                loader.copy_in(
                    pm + "mlp.shared_experts.down_proj.weight_offset",
                    loader.get_tensor(se + shared_down_name + ".weight_offset"),
                )
            # NOTE: shared_experts.{gate_up,down}_proj.process_weights_after_loading
            # is NOT called here. It is called exactly once via
            # DeepseekV4MoE.process_weights_after_loading (line ~816) at the end of
            # the per-layer load loop (load_weights line ~1187). Calling it here
            # too would transpose the weight twice (process_weights is not
            # idempotent), leaving it in [out, in] layout and tripping quant_matmul
            # "x1 dim[-1] must match x2 dim[-2], got 4096 vs 512".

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

"""MiniMax-M3 inference with the ModelSlim W8A8 checkpoint."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn as nn
from xllm_kernel.ops.attention.msa import (
    MINIMAX_M3_QKNORM_ROPE_CACHE,
    MINIMAX_M3_SPARSE_ATTENTION,
    prepare_minimax_m3_qknorm_rope_cache,
    prepare_minimax_m3_sparse_attention,
)
from xllm_kernel.ops.kv_cache import reshape_paged_cache
from xllm_kernel.ops.positional_encoding import partial_rotary_embedding

from xllm.python.distributed.collectives import tp_all_reduce
from xllm.python.layers import Attention, ColumnParallelLinear, HiddenParallelEmbedding, RotaryEmbedding
from xllm.python.layers.layernorm import GemmaRMSNorm
from xllm.python.layers.minimax_m3_moe import (
    MiniMaxM3Dispatch,
    MiniMaxM3MLP,
    MiniMaxM3MoE,
    MiniMaxM3MoEBatch,
    read_symmetric_w8a8_projection,
)
from xllm.python.layers.rotary_embedding import gather_half_rope_cos_sin
from xllm.python.model_executor.forward_context import get_forward_context, in_acl_graph, record_layer_event
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
    gqa_head_split,
    gqa_qkv_shards,
    load_causal_lm_weights,
    load_gqa_fused_attention,
)
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import MultimodalEmbeddings, PyModelBase
from xllm.python.models.deepseek_v32 import W8A8DynamicLinear

if TYPE_CHECKING:
    from xllm_kernel.registry import PreparedKernel

    from xllm.python.attention.backend import AttentionMetadata, LayerCache
    from xllm.python.model_executor.forward_context import ForwardContext

# The query projection is wider than the residual stream.
_NUM_HEADS = 64
_NUM_KV_HEADS = 4
_HEAD_DIM = 128
_PAGE_SIZE = 128


@dataclass(frozen=True)
class MiniMaxM3Config:
    hidden_size: int
    moe_intermediate_size: int
    dense_intermediate_size: int
    shared_intermediate_size: int
    n_shared_experts: int
    num_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    swiglu_alpha: float
    swiglu_beta: float
    swiglu_limit: float
    vocab_size: int
    tie_word_embeddings: bool
    rotary_dim: int
    rope_theta: float
    max_position_embeddings: int
    rms_norm_eps: float
    moe_layers: tuple[bool, ...]
    sparse_layers: tuple[bool, ...]
    dtype: torch.dtype
    layers_to_capture: tuple[int, ...] = ()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> MiniMaxM3Config:
        # ModelArgs owns the cache layout. Only M3-specific options and
        # the MoE layer map need to be read from the checkpoint.
        m3_path = Path(config["model_path"]) / "config.json"
        text = json.loads(m3_path.read_text(encoding="utf-8"))["text_config"]
        sparse = text["sparse_attention_config"]
        moe_layers = tuple(bool(layer) for layer in text["moe_layer_freq"])
        sparse_layers = tuple(bool(layer) for layer in config["indexer_enabled_layers"])
        n_layers = int(config["n_layers"])
        heads = (int(config["n_heads"]), int(config["n_kv_heads"]), int(config["head_dim"]))
        if heads != (_NUM_HEADS, _NUM_KV_HEADS, _HEAD_DIM):
            raise ValueError("MiniMax-M3 expects 64 query heads, 4 KV heads and head dimension 128")
        if len(moe_layers) != n_layers or len(sparse_layers) != n_layers:
            raise ValueError("MiniMax-M3 layer maps must contain one entry per decoder layer")
        if not sparse["use_sparse_attention"] or (
            config["index_n_heads"],
            config["index_head_dim"],
            sparse["sparse_block_size"],
            config["index_topk"],
            sparse["sparse_init_block"],
            sparse["sparse_local_block"],
            sparse["sparse_score_type"],
        ) != (_NUM_KV_HEADS, _HEAD_DIM, _PAGE_SIZE, 16, 0, 1, "max"):
            raise ValueError("Unsupported MiniMax-M3 sparse attention configuration")
        if any(
            on and not disabled
            for on, disabled in zip(sparse_layers, sparse["sparse_disable_index_value"], strict=True)
        ):
            raise ValueError("MiniMax-M3 sparse attention requires index V to be disabled")
        if (
            not text["use_gemma_norm"]
            or not config["use_qk_norm"]
            or text["qk_norm_type"] != "per_head"
            or config["attention_bias"]
            or text.get("attention_output_gate", False)
            or config["hidden_act"] != "swigluoai"
            or config["scoring_func"] != "sigmoid"
            or not text.get("use_routing_bias", False)
        ):
            raise ValueError("Unsupported MiniMax-M3 normalization, attention or MoE settings")
        dtype = PyModelBase.resolve_dtype(config)
        if dtype != torch.bfloat16:
            raise ValueError("MiniMax-M3 requires BF16 activations")
        return cls(
            hidden_size=int(config["hidden_size"]),
            moe_intermediate_size=int(config["moe_intermediate_size"]),
            dense_intermediate_size=int(config["intermediate_size"]),
            shared_intermediate_size=int(config["shared_expert_intermediate_size"]),
            n_shared_experts=int(config["n_shared_experts"]),
            num_experts=int(config["n_routed_experts"]),
            num_experts_per_tok=int(config["num_experts_per_tok"]),
            routed_scaling_factor=float(config["routed_scaling_factor"]),
            swiglu_alpha=float(text["swiglu_alpha"]),
            swiglu_beta=float(text.get("swiglu_beta", 1.0)),
            swiglu_limit=float(config["swiglu_limit"]),
            vocab_size=int(config["vocab_size"]),
            tie_word_embeddings=bool(config["tie_word_embeddings"]),
            rotary_dim=int(config["rotary_dim"]),
            rope_theta=float(config["rope_theta"]),
            max_position_embeddings=int(config["max_position_embeddings"]),
            rms_norm_eps=float(config["rms_norm_eps"]),
            moe_layers=moe_layers,
            sparse_layers=sparse_layers,
            dtype=dtype,
            layers_to_capture=tuple(config.get("layers_to_capture") or ()),
        )


def _parallel_context(parallel: dict[str, Any], num_experts: int) -> ParallelLoadContext:
    tp_size = int(parallel["tp_size"])
    dp_size = int(parallel["dp_size"])
    ep_size = int(parallel["ep_size"])
    moe_tp_size = int(parallel["moe_tp_size"])
    if int(parallel.get("cp_size", 1)) != 1:
        raise ValueError("MiniMax-M3 requires CP1")
    if tp_size not in (_NUM_KV_HEADS, 2 * _NUM_KV_HEADS, 4 * _NUM_KV_HEADS):
        raise ValueError("MiniMax-M3 requires evenly split Q heads and 1, 2, or 4 TP ranks per KV head")
    if ep_size != tp_size * dp_size or moe_tp_size != 1 or num_experts % ep_size:
        raise ValueError("MiniMax-M3 requires full-world EP with an even expert split")
    return ParallelLoadContext(
        tp_size=tp_size,
        tp_rank=int(parallel["tp_rank"]),
        dp_size=dp_size,
        dp_rank=int(parallel["dp_rank"]),
        ep_size=ep_size,
        ep_rank=int(parallel["ep_rank"]),
        moe_tp_size=moe_tp_size,
        moe_tp_rank=int(parallel["moe_tp_rank"]),
    )


class _PageBatch(NamedTuple):
    table: torch.Tensor
    offsets: torch.Tensor
    lengths: torch.Tensor


def _prefill_block_table(metadata: AttentionMetadata) -> torch.Tensor:
    """Dense prefill exposes KV pages in CSR form. Only the sparse layers need a padded table."""
    indptr = metadata.paged_kv_indptr
    pages = metadata.paged_kv_indices
    if indptr is None or pages is None or indptr.numel() != metadata.q_cu_seq_lens.numel() or not pages.numel():
        raise ValueError("MiniMax-M3 requires paged KV metadata for prefill")
    if indptr.numel() == 2:
        return pages.view(1, -1)

    lengths = metadata.kv_seq_lens_host_values
    if not lengths:
        raise ValueError("MiniMax-M3 requires host KV lengths for batched prefill")
    width = (max(lengths) + _PAGE_SIZE - 1) // _PAGE_SIZE
    positions = indptr[:-1, None] + torch.arange(width, dtype=indptr.dtype, device=indptr.device)
    padding = positions >= indptr[1:, None]
    positions.masked_fill_(padding, 0)
    table = pages.index_select(0, positions.flatten()).view_as(positions)
    return table.masked_fill_(padding, 0)


def _page_batch(context: ForwardContext) -> _PageBatch:
    cached = context.layer_shared_cache.get(_PageBatch)
    if isinstance(cached, _PageBatch):
        return cached

    metadata = context.metadata
    lengths = metadata.kv_seq_lens
    table = metadata.block_table
    if lengths is None:
        raise ValueError("MiniMax-M3 requires paged block tables and KV lengths")
    q_cu_seq_lens = metadata.q_cu_seq_lens
    if q_cu_seq_lens.numel() != lengths.numel() + 1:
        raise ValueError("MiniMax-M3 query offsets must cover all live requests")
    if table is None:
        table = _prefill_block_table(metadata)
    device = context.device
    batch = _PageBatch(
        table.to(device=device, dtype=torch.int32).contiguous(),
        q_cu_seq_lens.to(device=device, dtype=torch.int32).contiguous(),
        lengths.to(device=device, dtype=torch.int32).contiguous(),
    )
    context.layer_shared_cache[_PageBatch] = batch
    return batch


class _IndexedRoPE(NamedTuple):
    table: torch.Tensor
    positions: torch.Tensor


class _MiniMaxM3PagedAttention(Attention):
    """Expose every layer to the paged GQA backend, including fully sparse models."""

    def __init__(self, tp_size: int, layer_id: int) -> None:
        num_heads, num_kv_heads = gqa_head_split(_NUM_HEADS, _NUM_KV_HEADS, tp_size)
        super().__init__(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=_HEAD_DIM,
            sliding_window=0,
            layer_id=layer_id,
        )
        self.qknorm_rope_cache: PreparedKernel | None = None

    def prepare_indexed_gqa(self, cache: LayerCache) -> None:
        if cache.key is None or cache.value is None or cache.index is None:
            raise ValueError("MiniMax-M3 requires bound K/V and Index K pages")
        prepare_minimax_m3_sparse_attention(cache.key, cache.value, cache.index, self.num_heads, self.scale)
        if self.qknorm_rope_cache is not None:
            # Precompile the graph runner's static position and slot dtypes.
            prepare_minimax_m3_qknorm_rope_cache(
                cache.key, cache.value, cache.index, self.num_heads, torch.int32, torch.int32, torch.float32
            )


class MiniMaxM3Attention(nn.Module):
    def __init__(
        self,
        cfg: MiniMaxM3Config,
        tp_size: int,
        layer_id: int,
        device: torch.device,
        sparse_attention: PreparedKernel | None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.sparse_attention = sparse_attention
        self.attn = _MiniMaxM3PagedAttention(tp_size, layer_id)
        self.q_size = self.attn.num_heads * self.attn.head_dim
        self.kv_size = self.attn.num_kv_heads * self.attn.head_dim
        self.qkv_proj: W8A8DynamicLinear | nn.Linear = W8A8DynamicLinear(
            cfg.hidden_size, self.q_size + 2 * self.kv_size, device
        )
        self.o_proj = W8A8DynamicLinear(self.q_size, cfg.hidden_size, device)
        # The shared GQA loader reads both projections' optional bias.
        self.qkv_proj.register_parameter("bias", None)
        self.o_proj.register_parameter("bias", None)
        self.q_norm = GemmaRMSNorm(_HEAD_DIM, cfg.rms_norm_eps, device=device)
        self.k_norm = GemmaRMSNorm(_HEAD_DIM, cfg.rms_norm_eps, device=device)
        if sparse_attention is not None:
            if cfg.rotary_dim == 64 and all(cfg.sparse_layers):
                self.attn.qknorm_rope_cache = MINIMAX_M3_QKNORM_ROPE_CACHE.prepared
            self.indexer_proj = nn.Linear(
                cfg.hidden_size, self.kv_size + _HEAD_DIM, bias=False, dtype=cfg.dtype, device=device
            )
            self.index_q_norm = GemmaRMSNorm(_HEAD_DIM, cfg.rms_norm_eps, device=device)
            self.index_k_norm = GemmaRMSNorm(_HEAD_DIM, cfg.rms_norm_eps, device=device)

    def _normalize_and_rotate(
        self,
        value: torch.Tensor,
        norm: GemmaRMSNorm,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        value = norm(value.unflatten(-1, (-1, _HEAD_DIM)))
        return partial_rotary_embedding(value, cos, sin)

    def _split_qkv(
        self, qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = self._normalize_and_rotate(q, self.q_norm, cos, sin)
        k = self._normalize_and_rotate(k, self.k_norm, cos, sin)
        return q, k, v.unflatten(-1, (-1, _HEAD_DIM)).contiguous()

    def forward(
        self,
        hidden: torch.Tensor,
        rotary: _IndexedRoPE | tuple[torch.Tensor, torch.Tensor],
        moe_batch: MiniMaxM3MoEBatch | None = None,
    ) -> torch.Tensor:
        # Restore real packed rows before QKV. TP padding must never get KV slots.
        layout = moe_batch.layout if moe_batch is not None else None
        if layout is not None:
            hidden = layout.gather(hidden)
        qkv = self.qkv_proj(hidden)
        if self.sparse_attention is None:
            q, k, v = self._split_qkv(qkv, *rotary)
            output = self.attn(q.flatten(-2), k.flatten(-2), v.flatten(-2))
        elif moe_batch is not None and moe_batch.is_dummy:
            # No local KV access. Keep the TP reduction and EP exchange.
            output = qkv.new_zeros((qkv.shape[0], self.q_size))
        else:
            output = self._sparse_forward(hidden, qkv, rotary)
        output = self.o_proj(output.reshape(-1, self.q_size))
        if layout is not None:
            return layout.reduce_scatter(output)
        tp_all_reduce(output)
        return output

    def _sparse_forward(
        self,
        hidden: torch.Tensor,
        qkv: torch.Tensor,
        rotary: _IndexedRoPE | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        context = get_forward_context()
        metadata = context.metadata
        # A DP rank that captures an empty batch can replay it with live requests.
        if qkv.shape[0] == 0 or (len(metadata.q_cu_seq_lens_host_values) == 1 and not in_acl_graph()):
            return qkv.new_zeros((qkv.shape[0], self.q_size))
        cache = context.layer_caches[self.attn.layer_id]
        slots = metadata.slot_mapping
        if cache.key is None or cache.value is None or cache.index is None or slots is None:
            raise RuntimeError("MiniMax-M3 requires bound K/V and Index K pages")
        if cache.full_block_rows is not None or metadata.has_kv_shard:
            raise RuntimeError("MiniMax-M3 requires unsharded paged KV block tables")
        if any(
            pool.ndim != 4 or pool.shape[1:] != (_PAGE_SIZE, 1, _HEAD_DIM) or pool.dtype != torch.bfloat16
            for pool in (cache.key, cache.value, cache.index)
        ):
            raise ValueError("MiniMax-M3 requires BF16 K/V and index caches with 128-token pages")
        batch = _page_batch(context)
        index_qk = self.indexer_proj(hidden)
        if isinstance(rotary, _IndexedRoPE):
            fused = self.attn.qknorm_rope_cache
            assert fused is not None
            q, index_q = fused.function(
                qkv,
                index_qk,
                rotary.table,
                rotary.positions,
                self.q_norm.weight,
                self.k_norm.weight,
                self.index_q_norm.weight,
                self.index_k_norm.weight,
                cache.key,
                cache.value,
                cache.index,
                slots,
                slots,
                qkv.shape[0],
                self.cfg.rms_norm_eps,
            )
        else:
            q, k, v = self._split_qkv(qkv, *rotary)
            index_q, index_k = index_qk.split((self.kv_size, _HEAD_DIM), dim=-1)
            index_q = self._normalize_and_rotate(index_q, self.index_q_norm, *rotary)
            index_k = self._normalize_and_rotate(index_k, self.index_k_norm, *rotary)
            reshape_paged_cache(slots, k, v, cache.key, cache.value)
            reshape_paged_cache(slots, index_k, index_k, cache.index, cache.index)
        assert self.sparse_attention is not None
        return self.sparse_attention.function(
            q, index_q, cache.key, cache.value, cache.index, batch.table, batch.offsets, batch.lengths, self.attn.scale
        )

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        # Validate each source before fusion can hide mismatched Q/K/V widths
        # or copy a floating-point checkpoint into an INT8 destination.
        shards = gqa_qkv_shards("", _NUM_KV_HEADS, context.tp_rank, context.tp_size)
        # Some ModelSlim checkpoints keep complete QKV groups in BF16.
        floating = weights.get_tensor("q_proj.weight").is_floating_point()
        hidden_size = self.cfg.hidden_size
        scales: list[torch.Tensor] = []
        for (name, rank, size), width in zip(shards, (self.q_size, self.kv_size, self.kv_size), strict=True):
            if floating:
                weight = weights.get_tensor(f"{name}.weight")
                if not weight.is_floating_point() or any(
                    weights.has(f"{name}.{suffix}") for suffix in ("weight_scale", "weight_offset", "deq_scale")
                ):
                    message = f"MiniMax-M3 expected an unquantized {name} to match q_proj"
                    raise ValueError(message)
            else:
                weight, scale = read_symmetric_w8a8_projection(weights, name)
                scales.append(weights.shard_value(scale, f"{name}.weight_scale", 0, rank, size))
            if weight.shape != (width * size, hidden_size):
                raise ValueError(f"MiniMax-M3 {name} has unexpected shape {tuple(weight.shape)}")
        _, output_scale = read_symmetric_w8a8_projection(weights, "o_proj")
        if floating:
            self.qkv_proj = nn.Linear(
                hidden_size,
                self.q_size + 2 * self.kv_size,
                bias=False,
                dtype=self.cfg.dtype,
                device=self.o_proj.weight.device,
            )
        load_gqa_fused_attention(self, weights, context, _NUM_KV_HEADS)
        if isinstance(self.qkv_proj, W8A8DynamicLinear):
            weights.copy(
                self.qkv_proj.get_buffer("weight_scale"), torch.cat(scales).unsqueeze(-1), "qkv_proj.weight_scale"
            )
            self.qkv_proj.get_buffer("weight_offset").zero_()
            self.qkv_proj.process_weights_after_loading()
        weights.copy(self.o_proj.weight_scale, output_scale.unsqueeze(-1), "o_proj.weight_scale")
        self.o_proj.weight_offset.zero_()
        if self.sparse_attention is not None:
            # The index query selects pages for the same KV head on every replica.
            _, kv_rank, kv_world_size = shards[1]
            index_shards = (("index_q_proj.weight", kv_rank, kv_world_size), ("index_k_proj.weight", 0, 1))
            for (name, _, size), width in zip(index_shards, (self.kv_size, _HEAD_DIM), strict=True):
                weight = weights.get_tensor(name)
                if not weight.is_floating_point():
                    raise TypeError(f"MiniMax-M3 {name} must be floating-point")
                if weight.shape != (width * size, hidden_size):
                    raise ValueError(f"MiniMax-M3 {name} has unexpected shape {tuple(weight.shape)}")
            weights.load_fused(self.indexer_proj.weight, index_shards, "indexer_proj.weight")
            weights.load_tensor(self.index_q_norm.weight, "index_q_norm.weight")
            weights.load_tensor(self.index_k_norm.weight, "index_k_norm.weight")
        self.o_proj.process_weights_after_loading()


class MiniMaxM3DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: MiniMaxM3Config,
        parallel: ParallelLoadContext,
        layer_id: int,
        device: torch.device,
        sparse_attention: PreparedKernel,
    ) -> None:
        super().__init__()
        self.input_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.post_attention_layernorm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        backend = sparse_attention if cfg.sparse_layers[layer_id] else None
        self.self_attn = MiniMaxM3Attention(cfg, parallel.tp_size, layer_id, device, backend)
        self.is_moe = cfg.moe_layers[layer_id]
        if self.is_moe:
            self.block_sparse_moe = MiniMaxM3MoE(cfg, parallel, device)
        else:
            self.mlp = MiniMaxM3MLP(cfg, parallel.tp_size, device, intermediate_size=cfg.dense_intermediate_size)

    def forward(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        rotary: _IndexedRoPE | tuple[torch.Tensor, torch.Tensor],
        moe_batch: MiniMaxM3MoEBatch | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        layout = moe_batch.layout if moe_batch is not None else None
        hidden = self.self_attn(hidden, rotary, moe_batch)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        if self.is_moe:
            assert moe_batch is not None
            hidden = self.block_sparse_moe(hidden, moe_batch=moe_batch)
        else:
            hidden = self.mlp(hidden, layout)
        return hidden, residual

    def load_weights(self, weights: ScopedWeightLoader, context: ParallelLoadContext) -> None:
        weights.load_tensor(self.input_layernorm.weight, "input_layernorm.weight")
        weights.load_tensor(self.post_attention_layernorm.weight, "post_attention_layernorm.weight")
        self.self_attn.load_weights(weights.with_prefix("self_attn."), context)
        if self.is_moe:
            self.block_sparse_moe.load_weights(weights.with_prefix("block_sparse_moe."), context)
        else:
            self.mlp.load_weights(weights.with_prefix("mlp."), context)


class MiniMaxM3Model(nn.Module):
    def __init__(self, cfg: MiniMaxM3Config, parallel: ParallelLoadContext, device: torch.device) -> None:
        super().__init__()
        sparse_attention = MINIMAX_M3_SPARSE_ATTENTION.prepared
        if sparse_attention is None:
            raise RuntimeError("MiniMax-M3 sparse attention requires Ascend A3 with TileLang enabled")
        self._moe_dispatch = MiniMaxM3Dispatch(cfg, parallel, device) if any(cfg.moe_layers) else None
        if self._moe_dispatch is not None:
            self.execution_metadata_builders = (self._moe_dispatch,)
            self.graph_capture_token_limit = self._moe_dispatch.graph_capture_token_limit
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size // parallel.tp_size, parallel.tp_size, dtype=cfg.dtype, device=device
        )
        self.rotary = RotaryEmbedding(
            cfg.rotary_dim, cfg.max_position_embeddings, cfg.rope_theta, dtype=cfg.dtype, device=device
        )
        self.layers = nn.ModuleList(
            MiniMaxM3DecoderLayer(cfg, parallel, i, device, sparse_attention) for i in range(len(cfg.sparse_layers))
        )
        self.norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.aux_hidden_capture = AuxHiddenCapture(cfg.layers_to_capture)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        moe_batch = self._moe_dispatch.prepare(hidden) if self._moe_dispatch is not None else None
        layout = moe_batch.layout if moe_batch is not None else None
        if layout is not None:
            hidden = layout.shard(hidden)
        aux = self.aux_hidden_capture.create_buffer(hidden)
        residual = None
        if self.layers[0].self_attn.attn.qknorm_rope_cache is not None:
            rotary = _IndexedRoPE(self.rotary.cos_sin_cache, positions.contiguous())
        else:
            rotary = gather_half_rope_cos_sin(self.rotary.cos_sin_cache, positions.to(torch.int64))
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, rotary, moe_batch)
            if aux is not None:
                self.aux_hidden_capture.capture_layer(i, hidden, residual, aux)
            record_layer_event(i)
        hidden, _ = self.norm(hidden, residual)
        if layout is not None:
            hidden = layout.gather(hidden)
            # All capture slots share the same TP token layout. Trim padding once.
            if aux is not None:
                aux = layout.gather(aux)
        return self.aux_hidden_capture.finalize(hidden, aux)


def _load_quarot_global_rotation(model_path: Path, hidden_size: int, device: torch.device) -> torch.Tensor | None:
    """Load the W8A8 hidden-state rotation used by DSpark for context projection and shared weights."""
    from safetensors import safe_open

    description = model_path / "quant_model_description.json"
    metadata = json.loads(description.read_text(encoding="utf-8")) if description.is_file() else {}
    optional = metadata.get("optional", {})
    source = optional.get("quarot", {}).get("rotation_map", {}).get("global_rotation")
    if not source:
        # Check headers only. A missing map would leave BF16 DSpark in the wrong basis.
        for candidate in (model_path / "optional").rglob("*.safetensors"):
            with safe_open(candidate, framework="pt") as weights:
                if "global_rotation" in weights.keys():
                    raise ValueError("MiniMax-M3 quant_model_description.json lacks a global_rotation mapping")
        return None

    rotation_path = (model_path / source).resolve()
    if not rotation_path.is_relative_to(model_path.resolve()):
        raise ValueError("MiniMax-M3 rotation file must be inside the model directory")
    with safe_open(rotation_path, framework="pt") as weights:
        rotation = weights.get_tensor("global_rotation")
    if rotation.shape != (hidden_size, hidden_size):
        raise ValueError("MiniMax-M3 global_rotation must span the target hidden dimension")
    return rotation.to(device=device, dtype=torch.float32)


class MiniMaxM3ForCausalLM(PyModelBase):
    accepts_visual_masks = True

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.cfg = MiniMaxM3Config.from_config(config)
        self._parallel = _parallel_context(parallel_config, self.cfg.num_experts)
        if self.cfg.layers_to_capture:
            self.hidden_rotation = _load_quarot_global_rotation(
                Path(config["model_path"]), self.cfg.hidden_size, device
            )
        self.model = MiniMaxM3Model(self.cfg, self._parallel, device)
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // self._parallel.tp_size,
            self._parallel.tp_size,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=device,
        )

    def configure_runtime(self, config: dict[str, Any]) -> None:
        if config.get("enable_torch_compile"):
            raise ValueError("MiniMax-M3 paged sparse attention does not support torch.compile")
        if config.get("enable_vision"):
            from xllm.python.models.minimax_m3_vl import MiniMaxM3Vision

            self.vision_model = MiniMaxM3Vision(config, self.model.embed_tokens.weight.device).eval()

    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values, grid_thw)

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor | None = None,
        video_embeds: torch.Tensor | None = None,
        *,
        image_mask: torch.Tensor | None = None,
        video_mask: torch.Tensor | None = None,
    ) -> MultimodalEmbeddings:
        # Text in another sequence may contain the same token ID as a visual placeholder.
        visual_rows = []
        for embeds, mask in ((image_embeds, image_mask), (video_embeds, video_mask)):
            if embeds is None:
                continue
            if mask is None or mask.shape != input_ids.shape:
                raise ValueError("MiniMax-M3 requires a visual mask aligned with the scheduled tokens")
            indices = mask.nonzero().flatten()
            expected_shape = (indices.numel(), self.cfg.hidden_size)
            if tuple(embeds.shape) != expected_shape:
                raise ValueError(f"visual embedding shape {tuple(embeds.shape)} does not match {expected_shape}")
            if indices.numel():
                visual_rows.append((indices, embeds))
        inputs_embeds = self.model.embed_tokens(input_ids)
        for indices, embeds in visual_rows:
            inputs_embeds.index_copy_(0, indices, embeds.to(inputs_embeds))
        return MultimodalEmbeddings(inputs_embeds)

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        if hasattr(self, "vision_model"):
            self.vision_model.load_weights(ScopedWeightLoader(state_dicts))
        # The output head is a sibling of model, under either checkpoint root.
        weights = ScopedWeightLoader(
            state_dicts,
            src_prefixes=("language_model.", ""),
            name_aliases=lambda name: (name if name == "lm_head.weight" else "model." + name,),
        )
        load_causal_lm_weights(
            self.model,
            self.lm_head.weight,
            weights,
            self._parallel,
            tie_word_embeddings=self.cfg.tie_word_embeddings,
        )

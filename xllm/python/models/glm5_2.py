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

"""GLM-5.2 (model_type=glm_moe_dsa) causal LM, adapted from DeepSeek-V3.2.

Shared machinery is imported from ``deepseek_v32``: W8A8 linears, dense MLP,
MoE, YaRN RoPE, and the MLA RoPE helpers. Only the
GLM-5.2 structural deltas live here:

  * cross-layer top-k sharing -- ``indexer_types`` marks full/shared layers;
    shared layers skip the indexer and reuse the previous full layer's top-k.
  * indexer ``wq_b`` is W8A8 (not bf16 ``nn.Linear``).
  * indexer RoPE is configurable (``indexer_rope_interleave``); DSV3.2's
    indexer uses half-rotate only.
  * per-layer MLP type comes from ``mlp_layer_types`` (not a single
    ``first_k_dense_replace`` threshold).
  * YaRN coefficients are prepared once per model forward and shared across
    attention and indexer consumers (no per-layer rotary module).
"""

from __future__ import annotations

from typing import Any, ClassVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GlmMoeDsaConfig, PretrainedConfig
from xllm_kernel.ops.gemm import matmul_ein_sum

from xllm.python import distributed, kernels
from xllm.python.attention.attn_dp_collectives import (
    attention_latent_all_to_all_dp_tp,
    q_head_all_to_all_dp_tp,
    quantized_value_all_to_all_dp_tp,
)
from xllm.python.attention.attn_dp_layout import AttnDpLayout
from xllm.python.attention.backend import AttentionBackend
from xllm.python.device_stream import get_device_stream
from xllm.python.layers import ColumnParallelLinear
from xllm.python.model_config import ModelRuntime, ParallelConfig, model_args
from xllm.python.model_executor.cp_utils import (
    CpContext,
    cp_gather_kv,
    cp_shard_rows,
)
from xllm.python.model_executor.forward_context import (
    get_forward_context,
    wait_for_kv_layer,
)
from xllm.python.model_loader import W8A8WeightLoader, moe_shard
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.deepseek_v32 import (
    DeepseekV3CausalLMBase,
    DeepseekV3DecoderLayer,
    DeepseekV3Indexer,
    DeepseekV3MLAAttention,
    DeepseekV3MLP,
    DeepseekV3Model,
    DeepseekV3MoE,
    W8A8AttentionLinear,
    _validate_rope_cos_sin,
    dsa_kwargs,
)

_MLAPO_V2_Q_LORA_RANK = 1536
_MLAPO_V2_QK_NOPE_HEAD_DIM = 128
_MLAPO_V2_V_HEAD_DIM = 128


def glm52_config(config: dict[str, Any]) -> PretrainedConfig:
    values = dsa_kwargs(
        GlmMoeDsaConfig,
        config,
        model_type="glm_moe_dsa",
        original_max_position_embeddings=config.get("max_position_embeddings", GlmMoeDsaConfig.max_position_embeddings),
        rope_scaling_factor=1.0,
        index_skip_topk_offset=2,
        index_topk_freq=1,
        indexer_rope_interleave=True,
        num_nextn_predict_layers=0,
        index_share_for_mtp_iteration=False,
    )
    values["index_topk_pattern"] = config.get("index_topk_pattern") or None
    # An MTP graph can inherit maps sized for the target. Rebuild these using
    # the draft depth and index sharing schedule in GlmMoeDsaConfig.
    depth = values.get("num_hidden_layers", GlmMoeDsaConfig.num_hidden_layers)
    for name in ("layer_types", "indexer_types", "mlp_layer_types"):
        if values.get(name) and len(values[name]) != depth:
            values.pop(name)
    if values.get("mlp_layer_types"):
        # The native MTP schedule can use "moe" for a sparse layer.
        values["mlp_layer_types"] = ["sparse" if kind == "moe" else kind for kind in values["mlp_layer_types"]]
    return GlmMoeDsaConfig(**values)


def validate_glm52_config(cfg: PretrainedConfig, parallel: ParallelConfig) -> None:
    """Validate the orthogonal attention/DP and MoE EP topology."""
    if min(parallel.tp_size, parallel.ep_size, parallel.dp_size, parallel.cp_size, parallel.moe_tp_size) <= 0:
        raise ValueError("parallel sizes must be positive")
    if parallel.tp_size * parallel.dp_size * parallel.cp_size != parallel.world_size:
        raise ValueError("world_size must equal tp_size * dp_size * cp_size")
    if parallel.world_size % parallel.ep_size:
        raise ValueError(
            f"ep_size must divide world_size: ep_size={parallel.ep_size}, world_size={parallel.world_size}"
        )
    if cfg.n_routed_experts % parallel.ep_size:
        raise ValueError("n_routed_experts must be divisible by ep_size")
    if (
        parallel.ep_size > 1 or parallel.cp_size > 1
    ) and parallel.moe_tp_size * parallel.ep_size != parallel.world_size:
        raise ValueError("world_size must equal moe_tp_size * ep_size")
    moe_world, _ = moe_shard(parallel)
    if cfg.moe_intermediate_size % moe_world:
        raise ValueError("moe_intermediate_size must be divisible by moe_tp_size")
    if not 0 <= parallel.tp_rank < parallel.tp_size:
        raise ValueError("tp_rank must be in [0, tp_size)")
    if not 0 <= parallel.dp_rank < parallel.dp_size:
        raise ValueError("dp_rank must be in [0, dp_size)")
    if not 0 <= parallel.cp_rank < parallel.cp_size:
        raise ValueError("cp_rank must be in [0, cp_size)")
    if not 0 <= parallel.ep_rank < parallel.ep_size:
        raise ValueError("ep_rank must be in [0, ep_size)")
    if not 0 <= parallel.moe_tp_rank < parallel.moe_tp_size:
        raise ValueError("moe_tp_rank must be in [0, moe_tp_size)")
    if parallel.layerwise_split_size <= 0 or parallel.tp_size % parallel.layerwise_split_size:
        raise ValueError("layerwise_split_size must be a positive divisor of tp_size")
    if not 0 <= parallel.layerwise_split_rank < parallel.layerwise_split_size:
        raise ValueError("layerwise_split_rank must be in [0, layerwise_split_size)")
    if parallel.layerwise_split_size > 1 and parallel.cp_size > 1:
        raise ValueError("GLM5.2 Python does not support CP and layerwise split together")
    if parallel.enable_attn_dp_weight_sharding:
        if parallel.cp_size != 1 or parallel.layerwise_split_size != 1:
            raise ValueError("attention DP sharding requires cp_size=1 and layerwise_split_size=1")
        if parallel.dp_size <= 1:
            raise ValueError("attention DP sharding requires dp_size > 1")
        if cfg.num_attention_heads % (parallel.tp_size * parallel.dp_size):
            raise ValueError("attention heads must be divisible by tp_size * dp_size")


def attention_weight_shard(parallel: ParallelConfig) -> tuple[int, int]:
    """Keep each TP owner's head range contiguous across its DP peers."""
    if parallel.enable_attn_dp_weight_sharding:
        return parallel.tp_size * parallel.dp_size, parallel.tp_rank * parallel.dp_size + parallel.dp_rank
    return parallel.tp_size, parallel.tp_rank


def _load_w8a8_attention_projection(
    loader: W8A8WeightLoader,
    module: W8A8AttentionLinear,
    prefix: str,
    proj: str,
    shard_dims: dict[str, int] | None = None,
    *,
    world: int | None = None,
    rank: int | None = None,
) -> None:
    dynamic_activation = loader.w8a8_projection_uses_dynamic_activation(prefix, proj)
    module._set_dynamic_activation(dynamic_activation)
    loader.load_compatible_w8a8_projection(
        prefix,
        proj,
        shard_dims,
        dynamic_activation=dynamic_activation,
        world=world,
        rank=rank,
    )


def _attn_dp_execution_counts(parallel: ParallelConfig) -> tuple[int, ...]:
    counts = tuple(get_forward_context().metadata.dp_execution_token_counts)
    if len(counts) != parallel.dp_size or any(count <= 0 for count in counts):
        raise ValueError("attention DP requires positive execution token counts for every DP rank")
    return counts


def _attn_dp_owner_rows(value: torch.Tensor, parallel: ParallelConfig) -> torch.Tensor:
    counts = _attn_dp_execution_counts(parallel)
    padded_tokens = max(counts)
    if value.shape[0] != parallel.dp_size * padded_tokens:
        raise ValueError("attention DP output must contain all padded DP rows")
    return value.narrow(0, parallel.dp_rank * padded_tokens, counts[parallel.dp_rank])


def _attn_dp_gather_inputs(
    hidden: torch.Tensor, positions: torch.Tensor, parallel: ParallelConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = _attn_dp_execution_counts(parallel)
    local_tokens = counts[parallel.dp_rank]
    if hidden.shape[0] != local_tokens or positions.shape[0] != local_tokens:
        raise ValueError("attention DP execution counts must match local hidden and positions")
    pad = max(counts) - local_tokens
    hidden = F.pad(hidden, (0, 0, 0, pad))
    positions = F.pad(positions.to(torch.int64), (0, pad))
    hidden = distributed.all_gather(hidden, dim=0, world_size=parallel.dp_size, group_name="dp")
    positions = distributed.all_gather(positions, dim=0, world_size=parallel.dp_size, group_name="dp")
    return hidden, positions


class Glm52MLAAttention(DeepseekV3MLAAttention):
    """Checkpoint, index-sharing and CP/layerwise adapters for common MLA."""

    _linear_type = W8A8AttentionLinear

    def __init__(self, cfg: PretrainedConfig, runtime: ModelRuntime, layer_id: int, device: torch.device) -> None:
        super().__init__(cfg, runtime, layer_id, device)
        dtype = cfg.dtype
        self._attn_dp_layout: AttnDpLayout | None = None
        self.register_buffer("W_UV_owner", torch.empty(0, dtype=dtype, device=device), persistent=False)
        parallel = runtime.parallel
        if not parallel.enable_attn_dp_weight_sharding:
            return
        world, _ = attention_weight_shard(parallel)
        self.weight_heads_local = cfg.num_attention_heads // world
        self._attn_dp_layout = AttnDpLayout(
            world_size=world,
            num_heads=cfg.num_attention_heads,
            q_head_dim=cfg.kv_lora_rank + cfg.qk_rope_head_dim,
            kv_lora_rank=cfg.kv_lora_rank,
            dp_size=parallel.dp_size,
        )
        # Backend/cache metadata still describes TP-local owner heads. Only
        # the head-dependent projection weights are sharded over TP * DP.
        heads = self.weight_heads_local
        self.q_b_proj = W8A8AttentionLinear(
            cfg.q_lora_rank, heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), device
        )
        self.kv_b_proj = ColumnParallelLinear(
            cfg.kv_lora_rank,
            heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            world,
            dtype=dtype,
            device=device,
        )
        self.o_proj = W8A8AttentionLinear(heads * cfg.v_head_dim, cfg.hidden_size, device, row_parallel=True)
        self.W_UK = torch.empty(heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank, dtype=dtype, device=device)
        self.W_UV = torch.empty(heads, cfg.kv_lora_rank, cfg.v_head_dim, dtype=dtype, device=device)
        self._use_fused_mla_decode = False
        self._use_mlapo_v2 = False

    def process_weights_after_loading(self, owner_kv_b_proj: torch.Tensor | None = None) -> None:
        if self._attn_dp_layout is None:
            super().process_weights_after_loading()
            return
        if self.o_proj._dynamic_activation and owner_kv_b_proj is None:
            raise ValueError("dynamic attention DP requires the owner TP shard of kv_b_proj")
        self._prepare_separate_a_projections()
        self.q_b_proj.process_weights_after_loading()
        self.o_proj.process_weights_after_loading()
        if not self.o_proj._dynamic_activation and self.runtime.parallel.dp_rank != 0:
            # The inherited row-parallel linear adds bias only on tp_rank=0.
            # C4 spans DP as well, so only DP0 may contribute that bias.
            self.o_proj.quant_bias.zero_()
        weight = self.kv_b_proj.weight.data.view(
            self.weight_heads_local,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        w_uk, w_uv = weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=1)
        self.W_UK.copy_(w_uk.contiguous())
        if self.o_proj._dynamic_activation:
            owner_weight = owner_kv_b_proj.view(
                self.num_heads_local,
                self.qk_nope_head_dim + self.v_head_dim,
                self.kv_lora_rank,
            )
            self.W_UV_owner = (
                owner_weight[:, self.qk_nope_head_dim :]
                .transpose(1, 2)
                .to(device=self.W_UV.device, dtype=self.W_UV.dtype)
                .contiguous()
            )
            self.W_UV = self.W_UV.new_empty(0)
        else:
            self.W_UV.copy_(w_uv.transpose(1, 2).contiguous())
        # Preserve the parameter identity held by the checkpoint loader while
        # releasing the staging storage after absorbing UK/UV.
        self.kv_b_proj.weight.data = self.kv_b_proj.weight.new_empty(0)
        self._prepare_indexer_weights()

    def _mlapo_enabled(self) -> bool:
        cfg = self.cfg
        if not self.runtime.enable_mlapo or not self._use_fused_mla_decode:
            return False
        if (
            cfg.q_lora_rank != _MLAPO_V2_Q_LORA_RANK
            or cfg.qk_nope_head_dim != _MLAPO_V2_QK_NOPE_HEAD_DIM
            or cfg.v_head_dim != _MLAPO_V2_V_HEAD_DIM
        ):
            return False
        return cast("bool", kernels.supports_mla_preprocess_v2(cfg.kv_lora_rank, cfg.qk_rope_head_dim))

    def _init_a_projections(self, device: torch.device) -> None:
        cfg = self.cfg
        self._combined_qkv: W8A8AttentionLinear | None = None
        self.q_a_proj = W8A8AttentionLinear(cfg.hidden_size, cfg.q_lora_rank, device)
        self.kv_a_proj_with_mqa = W8A8AttentionLinear(cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_rope_head_dim, device)

    def _make_indexer(self, device: torch.device) -> Glm52Indexer | None:
        cfg = self.cfg
        layer_id = self.layer_id
        # A draft shared layer still needs K/cache updates, and full selection
        # on the first step. Target shared layers have no indexer at all.
        is_mtp = cfg.model_type.endswith("_mtp") and cfg.index_share_for_mtp_iteration
        self.is_shared = (
            not is_mtp
            and cfg.indexer_types is not None
            and layer_id < len(cfg.indexer_types)
            and cfg.indexer_types[layer_id] == "shared"
        )
        return None if self.is_shared else Glm52Indexer(cfg, self.runtime, device)

    def _prepare_a_projection(self) -> W8A8AttentionLinear | None:
        self._combined_qkv = W8A8AttentionLinear.combine(self.kv_a_proj_with_mqa, self.q_a_proj)
        return self._combined_qkv

    def _prepare_separate_a_projections(self) -> None:
        self.q_a_proj.process_weights_after_loading()
        self.kv_a_proj_with_mqa.process_weights_after_loading()

    def _prepare_indexer_weights(self) -> None:
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()

    def _a_projection(self) -> W8A8AttentionLinear | None:
        return self._combined_qkv

    def _project_separate_a(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_a_proj(hidden), self.kv_a_proj_with_mqa(hidden)

    def _can_fuse_input_norm_quant(self) -> bool:
        projection = self._a_projection()
        return (
            self._use_fused_mla_decode
            and not self.cfg.model_type.endswith("_mtp")
            and self.is_shared
            and self.indexer is None
            and self._attn_dp_layout is None
            and self._dynamic_mla_ready
            and isinstance(projection, W8A8AttentionLinear)
            and projection._dynamic_activation is True
        )

    def _can_fuse_decode(self) -> bool:
        if not super()._can_fuse_decode():
            return False
        ctx = get_forward_context()
        return ctx.cp_context is None and (
            self.runtime.parallel.layerwise_split_size <= 1
            or ctx.metadata.is_prefill
            or ctx.metadata.is_chunked_prefill
        )

    def _select_topk(
        self,
        hidden: torch.Tensor,
        q_c: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        backend: AttentionBackend,
        half_rope_cos: torch.Tensor,
        half_rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        query_cos_sin: tuple[torch.Tensor, torch.Tensor] | None,
        prev_topk: torch.Tensor | None,
        reuse_topk: bool,
    ) -> torch.Tensor:
        assert query_cos_sin is not None
        key_cos_sin = (rope_cos, rope_sin) if self.cfg.indexer_rope_interleave else (half_rope_cos, half_rope_sin)
        ctx = get_forward_context()
        cp_context = ctx.cp_context
        parallel = self.runtime.parallel
        layerwise = parallel.layerwise_split_size > 1 and not (
            ctx.metadata.is_prefill or ctx.metadata.is_chunked_prefill
        )
        layer_owner = self.layer_id % parallel.layerwise_split_size
        owns_layer_cache = parallel.layerwise_split_rank == layer_owner
        if reuse_topk:
            if prev_topk is None:
                raise ValueError("MTP DSA top-k reuse requires indices from the previous draft step")
            if self.indexer is not None and (not layerwise or owns_layer_cache):
                self.indexer.refresh_key_cache(hidden, backend.mla_index_context(self), key_cos_sin)
            topk = prev_topk
        elif self.indexer is not None:
            index_ctx = backend.mla_index_context(self)
            if layerwise and not owns_layer_cache:
                topk = torch.empty(
                    (hidden.shape[0], index_ctx.index_cache.size(2), self.cfg.index_topk),
                    dtype=torch.int32,
                    device=hidden.device,
                )
            elif layerwise or cp_context is None:
                topk = self.indexer.select_qli(hidden, q_c, index_ctx, query_cos_sin, key_cos_sin)
            else:
                # Indexer queries are packed to real CP-owned rows.  The key
                # side is all-gathered inside the indexer so the paged index
                # cache remains globally addressable.
                query_index = cp_context.query_index
                local_q_c = (
                    tuple(value.index_select(0, query_index) for value in q_c)
                    if isinstance(q_c, tuple)
                    else q_c.index_select(0, query_index)
                )
                topk = self.indexer.select_qli(
                    hidden.index_select(0, query_index),
                    local_q_c,
                    index_ctx,
                    query_cos_sin,
                    key_cos_sin,
                    cache_hidden=hidden,
                )
            if layerwise:
                distributed.broadcast_(topk, layer_owner, "layerwise")
        else:
            if prev_topk is None:
                raise ValueError(
                    "Shared DSA layers require top-k indices from a previous full indexer layer (prev_topk is None)."
                )
            topk = prev_topk
        return topk

    def _execute_attention(
        self,
        backend: AttentionBackend,
        q_latent: torch.Tensor,
        q_pe: torch.Tensor,
        k_latent_3d: torch.Tensor,
        k_pe_3d: torch.Tensor,
        topk: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx = get_forward_context()
        parallel = self.runtime.parallel
        layerwise = parallel.layerwise_split_size > 1 and not (
            ctx.metadata.is_prefill or ctx.metadata.is_chunked_prefill
        )
        layer_owner = self.layer_id % parallel.layerwise_split_size
        owns_layer_cache = parallel.layerwise_split_rank == layer_owner
        if layerwise:
            local_query = torch.cat((q_latent, q_pe), dim=-1)
            gathered_query = distributed.all_gather(
                local_query,
                dim=1,
                world_size=parallel.layerwise_split_size,
                group_name="layerwise",
            )
            latent_width = q_latent.shape[-1]
            gathered_q_latent = gathered_query[..., :latent_width]
            gathered_q_pe = gathered_query[..., latent_width:]
            if owns_layer_cache:
                gathered_attn_out = backend.execute_mla(
                    gathered_q_latent,
                    gathered_q_pe,
                    k_latent_3d,
                    k_pe_3d,
                    self,
                    topk=topk,
                )
            else:
                gathered_attn_out = torch.empty_like(gathered_q_latent)
            distributed.broadcast_(gathered_attn_out, layer_owner, "layerwise")
            head_offset = parallel.layerwise_split_rank * self.num_heads_local
            attn_out = gathered_attn_out.narrow(1, head_offset, self.num_heads_local)
        else:
            attn_out = backend.execute_mla(q_latent, q_pe, k_latent_3d, k_pe_3d, self, topk=topk)
        return attn_out

    def _forward_with_topk(
        self,
        hidden: torch.Tensor,
        half_rope_cos: torch.Tensor,
        half_rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        query_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk: torch.Tensor | None = None,
        reuse_topk: bool = False,
        hidden_scale: torch.Tensor | None = None,
        slot_mapping_int64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        layout = self._attn_dp_layout
        if layout is None:
            return super()._forward_with_topk(
                hidden,
                half_rope_cos,
                half_rope_sin,
                rope_cos,
                rope_sin,
                query_cos_sin,
                prev_topk,
                reuse_topk,
                hidden_scale,
                slot_mapping_int64,
            )
        if slot_mapping_int64 is not None:
            raise ValueError("attention DP separate projections do not consume prepared MLA INT64 slots")
        parallel = self.runtime.parallel
        counts = _attn_dp_execution_counts(parallel)
        local_tokens = counts[parallel.dp_rank]
        padded_tokens = max(counts)
        if hidden.shape[0] != parallel.dp_size * padded_tokens:
            raise ValueError("attention DP hidden must contain all padded DP rows")
        offset = parallel.dp_rank * padded_tokens
        local_hidden = hidden.narrow(0, offset, local_tokens)
        local_rope = tuple(
            value.narrow(0, offset, local_tokens) for value in (half_rope_cos, half_rope_sin, rope_cos, rope_sin)
        )
        if query_cos_sin is None:
            raise ValueError("attention DP requires indexer RoPE coefficients")
        local_query_cos_sin = tuple(value.narrow(0, offset, local_tokens) for value in query_cos_sin)
        backend = get_forward_context().attention_backend

        q_c, q = self._normalize_and_project_query(self.q_a_proj(hidden))
        local_q_c = (
            tuple(value.narrow(0, offset, local_tokens) for value in q_c)
            if isinstance(q_c, tuple)
            else q_c.narrow(0, offset, local_tokens)
        )
        q = q.view(hidden.shape[0], self.weight_heads_local, self.qk_nope_head_dim + self.qk_rope_head_dim)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_latent = matmul_ein_sum(q_nope, self.W_UK)
        owner_query = q_head_all_to_all_dp_tp(
            torch.cat((q_latent, q_rope), dim=-1),
            layout,
            local_tokens,
        )
        q_latent, q_rope = owner_query.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        q_pe = kernels.interleaved_rotary_embedding(q_rope, local_rope[2], local_rope[3])
        kv = self.kv_a_proj_with_mqa(local_hidden)
        k_latent_raw, k_rope = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_latent = self.kv_a_layernorm(k_latent_raw).unsqueeze(1)
        k_pe = kernels.interleaved_rotary_embedding(k_rope.unsqueeze(1), local_rope[2], local_rope[3])
        topk = self._select_topk(
            local_hidden, local_q_c, backend, *local_rope, local_query_cos_sin, prev_topk, reuse_topk
        )
        attn_out = backend.execute_mla(q_latent.contiguous(), q_pe, k_latent, k_pe, self, topk=topk)
        if self.o_proj._dynamic_activation:
            if self.W_UV_owner.numel() == 0:
                raise RuntimeError("dynamic attention DP requires full owner-local W_UV weights")
            owner_value = matmul_ein_sum(attn_out, self.W_UV_owner)
            owner_value = owner_value.reshape(local_tokens, self.num_heads_local * self.v_head_dim)
            value_i8, scale = kernels.dynamic_quant(owner_value)
            weight_value, weight_scale = quantized_value_all_to_all_dp_tp(
                value_i8,
                scale,
                layout,
                padded_tokens,
            )
            output = self.o_proj.forward_quantized(
                weight_value.reshape(hidden.shape[0], self.weight_heads_local * self.v_head_dim), weight_scale
            )
        else:
            weight_latent = attention_latent_all_to_all_dp_tp(
                attn_out,
                layout,
                padded_tokens,
            )
            value = matmul_ein_sum(weight_latent, self.W_UV)
            output = self.o_proj(value.reshape(hidden.shape[0], self.weight_heads_local * self.v_head_dim))
        output_dtype = output.dtype
        output = output.float().contiguous()
        distributed.all_reduce_(output, "attn_dp")
        return output.to(output_dtype), topk

    def forward(
        self,
        hidden: torch.Tensor,
        half_rope_cos: torch.Tensor,
        half_rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        indexer_query_cos_sin: tuple[torch.Tensor, torch.Tensor],
        prev_topk_indices: torch.Tensor | None = None,
        reuse_topk_indices: bool = False,
        hidden_scale: torch.Tensor | None = None,
        slot_mapping_int64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self._validate_hidden_scale(hidden, hidden_scale)
        rope_dtype = self.q_a_layernorm.weight.dtype if hidden_scale is not None else hidden.dtype
        _validate_rope_cos_sin((rope_cos, rope_sin), hidden, self.qk_rope_head_dim, True, "attention", rope_dtype)
        return self._forward_with_topk(
            hidden,
            half_rope_cos,
            half_rope_sin,
            rope_cos,
            rope_sin,
            indexer_query_cos_sin,
            prev_topk_indices,
            reuse_topk_indices,
            hidden_scale,
            slot_mapping_int64,
        )


class Glm52Indexer(DeepseekV3Indexer):
    """GLM checkpoint projections and optional DSA projection streams."""

    def __init__(self, cfg: PretrainedConfig, runtime: ModelRuntime, device: torch.device) -> None:
        super().__init__(cfg, device)
        if runtime.enable_dsa_multi_stream:
            self._weights_stream = get_device_stream(device, "dsa_indexer_weights")
            if not self.indexer_rope_interleave:
                self._q_stream = get_device_stream(device, "dsa_indexer_q")

    def _init_projections(self, cfg: PretrainedConfig, device: torch.device) -> None:
        dtype = cfg.dtype
        self.wq_b = W8A8AttentionLinear(cfg.q_lora_rank, self.n_head * self.head_dim, device)
        self.wk = nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=dtype, device=device)
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_head, bias=False, dtype=dtype, device=device)
        self.register_buffer(
            "_wk_weights_proj_weight",
            torch.empty(self.head_dim + self.n_head, cfg.hidden_size, dtype=dtype, device=device),
            persistent=False,
        )
        self._wk_weights_proj_ready = False

    def process_weights_after_loading(self) -> None:
        self.wq_b.process_weights_after_loading()
        with torch.no_grad():
            self._wk_weights_proj_weight.copy_(torch.cat((self.wk.weight, self.weights_proj.weight), dim=0))
        self._wk_weights_proj_ready = True

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._wk_weights_proj_ready = False

    def _project_k_and_weights(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._wk_weights_proj_ready:
            projected = F.linear(hidden, self._wk_weights_proj_weight)
            return projected[..., : self.head_dim], projected[..., self.head_dim :].contiguous()
        return self.wk(hidden), self.weights_proj(hidden)

    def _project_key(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.wk(hidden)

    def _project_weights(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.weights_proj(hidden)


class Glm52MoE(DeepseekV3MoE):
    """MoE with independent expert sharding and aligned CP token rows."""

    def __init__(
        self,
        cfg: PretrainedConfig,
        runtime: ModelRuntime,
        device: torch.device,
    ) -> None:
        super().__init__(cfg, runtime, device)
        # EP1 NPU models keep the ordinary reduction and overlap policy.
        self._enable_moe_finalize_routing = False
        if self.ep_size == 1 and self._expert_parallel_enabled:
            self._gate_overlap_enabled = False
            self._fine_overlap_enabled = False

    def _use_moe_finalize_routing(self, hidden: torch.Tensor) -> bool:
        if not super()._use_moe_finalize_routing(hidden):
            return False
        if hidden.device.type not in ("npu", "privateuseone"):
            return False
        return kernels.supports_fused_moe_gmm1(hidden.device)

    def _combine_expert_outputs(
        self,
        routed: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        shared: torch.Tensor,
        use_mega_moe: bool = False,
    ) -> torch.Tensor:
        if self.ep_size > 1:
            return super()._combine_expert_outputs(routed, shared, use_mega_moe)

        if isinstance(routed, tuple):
            permuted_output, probs, sorted_indices = routed
            final = kernels.moe_finalize_routing(
                permuted_output,
                shared,
                probs,
                sorted_indices,
            )
        else:
            final = routed + shared
        world, _ = self.expert_shard
        parallel = self.runtime.parallel
        if world > 1:
            # Reduction must cover the same shards used by both expert loaders.
            use_moe_tp = parallel.cp_size > 1 or world != parallel.tp_size or parallel.enable_attn_dp_weight_sharding
            distributed.all_reduce_(final, "moe_tp" if use_moe_tp else "tp")
        return final

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.runtime.parallel.enable_attn_dp_weight_sharding:
            use_mega_moe = self._should_use_mega_moe()
            # The model already materialized padded DP rows for all layers.
            if self._fine_overlap_enabled:
                return self._forward_fine_grained_parallel(hidden)
            if self._expert_parallel_enabled:
                return self._forward_parallel(hidden, use_mega_moe)
            return self._combine_expert_outputs(
                self._run_routed_experts(hidden, use_mega_moe), self._run_shared_experts(hidden), use_mega_moe
            )
        cp_context = get_forward_context().cp_context
        if cp_context is None:
            return super().forward(hidden)

        # MoE TP/EP groups span CP peers even at EP1. Every rank must reduce
        # the same token rows before returning to attention's local CP view.
        global_hidden = cp_gather_kv(hidden, cp_context)
        global_output = super().forward(global_hidden)
        return cp_shard_rows(global_output, cp_context)


class Glm52DecoderLayer(DeepseekV3DecoderLayer):
    _attention_cls: ClassVar[type[DeepseekV3MLAAttention]] = Glm52MLAAttention

    def _make_mlp(
        self, cfg: PretrainedConfig, runtime: ModelRuntime, device: torch.device
    ) -> DeepseekV3MLP | DeepseekV3MoE:
        layer_id = self.layer_id
        mlp_type = (
            cfg.mlp_layer_types[layer_id]
            if cfg.mlp_layer_types is not None and layer_id < len(cfg.mlp_layer_types)
            else ("dense" if layer_id < cfg.first_k_dense_replace else "sparse")
        )
        if mlp_type == "dense":
            return DeepseekV3MLP(cfg, runtime, device)
        return Glm52MoE(cfg, runtime, device)

    def _attention(
        self,
        hidden: torch.Tensor,
        half_rope_cos: torch.Tensor,
        half_rope_sin: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        query_cos_sin: tuple[torch.Tensor, torch.Tensor] | None,
        prev_topk: torch.Tensor | None,
        reuse_topk: bool,
        hidden_scale: torch.Tensor | None = None,
        slot_mapping_int64: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert query_cos_sin is not None
        wait_for_kv_layer(self.layer_id)
        return self.self_attn(
            hidden,
            half_rope_cos,
            half_rope_sin,
            rope_cos,
            rope_sin,
            query_cos_sin,
            prev_topk,
            reuse_topk,
            hidden_scale,
            slot_mapping_int64,
        )


class Glm52Model(DeepseekV3Model):
    _decoder_cls: ClassVar[type[DeepseekV3DecoderLayer]] = Glm52DecoderLayer
    supports_layerwise_kv_load = True

    def __init__(self, cfg: PretrainedConfig, runtime: ModelRuntime, device: torch.device) -> None:
        super().__init__(cfg, runtime, device)
        self.aux_hidden_capture = AuxHiddenCapture(runtime.layers_to_capture)

    def _cp_context(self) -> CpContext | None:
        return get_forward_context().cp_context

    def _indexer_interleaved(self) -> bool:
        return self.cfg.indexer_rope_interleave

    def _prepare_mla_slots(self) -> torch.Tensor | None:
        if len(self.layers) <= 1 or self.cfg.model_type.endswith("_mtp"):
            return None
        attention = self.layers[0].self_attn
        if not attention._dynamic_mla_ready or not attention._can_fuse_decode():
            return None
        context = get_forward_context().attention_backend.mla_preprocess_context(attention)
        if context is None or not kernels.supports_mla_kv_cache_slot_reuse(context.kv_cache):
            return None
        # Captured once before the layer loop, and refreshed from live slots on every replay.
        return context.slot_mapping.to(torch.int64)

    def _prepare_layer_inputs(
        self, hidden: torch.Tensor, positions: torch.Tensor, cp_context: CpContext | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, torch.Tensor]]:
        if self.runtime.parallel.enable_attn_dp_weight_sharding:
            if cp_context is not None:
                raise ValueError("attention DP sharding does not support CP")
            hidden, positions = _attn_dp_gather_inputs(hidden, positions, self.runtime.parallel)
        return super()._prepare_layer_inputs(hidden, positions, cp_context)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        output = super().forward(input_ids, positions)
        parallel = self.runtime.parallel
        if not parallel.enable_attn_dp_weight_sharding:
            return output
        if isinstance(output, tuple):
            return tuple(_attn_dp_owner_rows(value, parallel) for value in output)
        return _attn_dp_owner_rows(output, parallel)


class Glm52ForCausalLM(DeepseekV3CausalLMBase):
    """GLM-5.2 causal LM. Registered under ``model_type='glm_moe_dsa'``."""

    def __init__(
        self, config: dict[str, Any] | PretrainedConfig, parallel_config: dict[str, Any], device: torch.device
    ) -> None:
        super().__init__()
        config = model_args(config)
        self.runtime = ModelRuntime.from_args(config, parallel_config)
        self.cfg = glm52_config(config)
        validate_glm52_config(self.cfg, self.runtime.parallel)
        self.device = device
        tp = self.runtime.parallel.tp_size
        assert self.cfg.vocab_size % tp == 0
        self.lm_head: nn.Module | None = None
        self._build_model()

    def _build_model(self) -> None:
        tp = self.runtime.parallel.tp_size
        self.model = Glm52Model(self.cfg, self.runtime, self.device)
        self.lm_head = ColumnParallelLinear(
            self.cfg.hidden_size,
            self.cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=self.device,
        )

    def load_decoder_weights(self, loader: W8A8WeightLoader) -> None:
        cfg = self.cfg
        parallel = self.runtime.parallel
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}."
            loader.copy_replicated(p + "input_layernorm.weight")
            loader.copy_replicated(p + "post_attention_layernorm.weight")
            attn = p + "self_attn."
            attention = self.model.layers[i].self_attn
            attn_world, attn_rank = attention_weight_shard(parallel)
            _load_w8a8_attention_projection(loader, attention.q_a_proj, attn, "q_a_proj")
            loader.copy_replicated(attn + "q_a_layernorm.weight")
            _load_w8a8_attention_projection(
                loader,
                attention.q_b_proj,
                attn,
                "q_b_proj",
                {
                    "weight": 0,
                    "deq_scale": 0,
                    "quant_bias": 0,
                    "weight_scale": 0,
                    "weight_offset": 0,
                },
                world=attn_world,
                rank=attn_rank,
            )
            _load_w8a8_attention_projection(
                loader,
                attention.kv_a_proj_with_mqa,
                attn,
                "kv_a_proj_with_mqa",
            )
            loader.copy_replicated(attn + "kv_a_layernorm.weight")
            loader.copy_in(
                attn + "kv_b_proj.weight",
                loader.load_shard(attn + "kv_b_proj.weight", dim=0, world=attn_world, rank=attn_rank),
            )
            _load_w8a8_attention_projection(
                loader, attention.o_proj, attn, "o_proj", {"weight": 1}, world=attn_world, rank=attn_rank
            )
            if not attention.is_shared:
                idx = attn + "indexer."
                assert attention.indexer is not None
                _load_w8a8_attention_projection(loader, attention.indexer.wq_b, idx, "wq_b")
                loader.copy_replicated(idx + "wk.weight")
                loader.copy_replicated(idx + "k_norm.weight")
                loader.copy_replicated(idx + "k_norm.bias")
                loader.copy_replicated(idx + "weights_proj.weight")
            if parallel.enable_attn_dp_weight_sharding and attention.o_proj._dynamic_activation:
                # Quantize the complete owner TP row before splitting its V
                # features; shard-local scales would change W8A8 numerics.
                owner_kv_b = loader.load_shard(
                    attn + "kv_b_proj.weight",
                    dim=0,
                    world=parallel.tp_size,
                    rank=parallel.tp_rank,
                )
                attention.process_weights_after_loading(owner_kv_b)
                del owner_kv_b
            else:
                attention.process_weights_after_loading()

            self.model.layers[i].mlp.load_from_checkpoint(loader, p + "mlp.")

        loader.copy_replicated("model.norm.weight")

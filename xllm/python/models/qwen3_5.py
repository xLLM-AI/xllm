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

"""Qwen3.5 hybrid-attention causal LM for the Python executor."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
import torch.nn as nn

from xllm.python import distributed
from xllm.python.layers import ColumnParallelLinear, HiddenParallelEmbedding
from xllm.python.layers.flash_comm1 import FlashComm1MetadataBuilder, get_flash_comm1_context
from xllm.python.layers.moe_parallel import (
    Eplv2CommPolicy,
    Eplv2Metadata,
    Eplv2MetadataBuilder,
    TokenParallelLayout,
)
from xllm.python.layers.qwen3_5.common import PartialRotaryEmbedding
from xllm.python.layers.qwen3_5.decoder_layer import Qwen3_5DecoderLayer, get_qwen3_5_decoder_layer_class
from xllm.python.model_executor.forward_context import (
    ExecutionMetadataBuilder,
    get_execution_context,
    get_forward_context_or_none,
    in_acl_graph,
    record_layer_event,
)
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    StateDictLike,
    gqa_head_split,
    load_causal_lm_weights,
)
from xllm.python.models.aux_hidden_capture import AuxHiddenCapture
from xllm.python.models.base import PyModelBase, pick_config_value


@dataclass
class Qwen3_5Config:
    dtype: torch.dtype
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    rope_scaling_mrope_section: list[int]
    rope_scaling_mrope_interleaved: bool
    max_position_embeddings: int
    vocab_size: int
    layer_types: list[str]
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    attention_bias: bool
    attn_output_gate: bool
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    decoder_sparse_step: int
    mlp_only_layers: list[int]
    norm_topk_prob: bool
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    tp_size: int
    tp_rank: int
    dp_size: int
    dp_rank: int
    world_size: int
    moe_tp_size: int
    moe_tp_rank: int
    ep_size: int
    ep_rank: int
    enable_mega_moe: bool
    mega_moe_context: torch.Tensor | None
    mega_moe_ccl_buffer_size: int
    mega_moe_num_max_tokens_per_rank: int
    expert_parallel_degree: int = 0
    eplv2_sequence_parallel: bool = True
    eplv2_comm_mode: str = "auto"
    eplv2_mc2_max_tokens_per_rank: int = 512
    enable_flashcomm1: bool = False
    flashcomm1_min_prefill_tokens: int = 8192
    enable_mmrs_fusion: bool = False
    mmrs_comm_mode: str = "aiv"
    layers_to_capture: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any], parallel_config: dict[str, Any]) -> Qwen3_5Config:
        n_layers = int(pick_config_value(d, "n_layers", "num_hidden_layers", default=0))
        interval = int(pick_config_value(d, "full_attention_interval", default=4))
        layer_types = list(pick_config_value(d, "layer_types", default=[]))
        if not layer_types:
            layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n_layers)]
        if len(layer_types) != n_layers:
            raise ValueError("layer_types must contain one entry per hidden layer")

        hidden_size = int(pick_config_value(d, "hidden_size", default=0))
        n_heads = int(pick_config_value(d, "n_heads", "num_attention_heads", default=0))
        tp_size = int(pick_config_value(parallel_config, "tp_size", default=1))
        dp_size = int(pick_config_value(parallel_config, "dp_size", default=1))
        world_size = int(pick_config_value(parallel_config, "world_size", default=tp_size * dp_size))
        ep_size = int(pick_config_value(parallel_config, "ep_size", default=1))
        expert_parallel_degree = int(pick_config_value(parallel_config, "expert_parallel_degree", default=0))
        eplv2_sp = bool(
            int(pick_config_value(d, "eplv2_sequence_parallel", default=os.getenv("XLLM_EPLV2_SEQUENCE_PARALLEL", "1")))
        )
        eplv2_comm_mode = str(
            pick_config_value(d, "eplv2_comm_mode", default=os.getenv("XLLM_EPLV2_COMM_MODE", "auto"))
        )
        eplv2_mc2_max_tokens = int(
            pick_config_value(d, "eplv2_mc2_max_tokens_per_rank", default=os.getenv("XLLM_EPLV2_MC2_MAX_TOKENS", "512"))
        )
        rope_parameters = pick_config_value(d, "rope_parameters", default={})
        if not isinstance(rope_parameters, dict):
            rope_parameters = {}
        rope_scaling = pick_config_value(d, "rope_scaling", default={})
        if not isinstance(rope_scaling, dict):
            rope_scaling = {}
        mrope_section = pick_config_value(
            d,
            "rope_scaling_mrope_section",
            default=rope_parameters.get(
                "mrope_section",
                rope_scaling.get("mrope_section", []),
            ),
        )
        mrope_interleaved = pick_config_value(
            d,
            "rope_scaling_mrope_interleaved",
            default=rope_parameters.get(
                "mrope_interleaved",
                rope_scaling.get("mrope_interleaved", False),
            ),
        )

        return cls(
            dtype=PyModelBase.resolve_dtype(d),
            hidden_size=hidden_size,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=int(pick_config_value(d, "n_kv_heads", "num_key_value_heads", default=0)),
            head_dim=int(pick_config_value(d, "head_dim", default=hidden_size // n_heads)),
            intermediate_size=int(pick_config_value(d, "intermediate_size", default=0)),
            rms_norm_eps=float(pick_config_value(d, "rms_norm_eps", default=1e-6)),
            rope_theta=float(pick_config_value(d, "rope_theta", default=1e7)),
            partial_rotary_factor=float(pick_config_value(d, "partial_rotary_factor", default=0.25)),
            rope_scaling_mrope_section=[int(section) for section in mrope_section],
            rope_scaling_mrope_interleaved=bool(mrope_interleaved),
            max_position_embeddings=int(pick_config_value(d, "max_position_embeddings", default=262144)),
            vocab_size=int(pick_config_value(d, "vocab_size", default=248320)),
            layer_types=layer_types,
            linear_conv_kernel_dim=int(pick_config_value(d, "linear_conv_kernel_dim", default=4)),
            linear_key_head_dim=int(pick_config_value(d, "linear_key_head_dim", default=128)),
            linear_value_head_dim=int(pick_config_value(d, "linear_value_head_dim", default=128)),
            linear_num_key_heads=int(pick_config_value(d, "linear_num_key_heads", default=16)),
            linear_num_value_heads=int(pick_config_value(d, "linear_num_value_heads", default=32)),
            attention_bias=bool(pick_config_value(d, "attention_bias", default=False)),
            attn_output_gate=bool(pick_config_value(d, "attn_output_gate", default=True)),
            tie_word_embeddings=bool(pick_config_value(d, "tie_word_embeddings", default=False)),
            num_experts=int(pick_config_value(d, "num_experts", "n_routed_experts", default=0)),
            num_experts_per_tok=int(pick_config_value(d, "num_experts_per_tok", default=0)),
            decoder_sparse_step=int(pick_config_value(d, "decoder_sparse_step", default=1)),
            mlp_only_layers=[int(layer_id) for layer_id in pick_config_value(d, "mlp_only_layers", default=[])],
            norm_topk_prob=bool(pick_config_value(d, "norm_topk_prob", default=True)),
            moe_intermediate_size=int(pick_config_value(d, "moe_intermediate_size", default=0)),
            shared_expert_intermediate_size=int(pick_config_value(d, "shared_expert_intermediate_size", default=0)),
            tp_size=tp_size,
            tp_rank=int(pick_config_value(parallel_config, "tp_rank", default=0)),
            dp_size=dp_size,
            dp_rank=int(pick_config_value(parallel_config, "dp_rank", default=0)),
            world_size=world_size,
            moe_tp_size=int(pick_config_value(parallel_config, "moe_tp_size", default=world_size // max(ep_size, 1))),
            moe_tp_rank=int(pick_config_value(parallel_config, "moe_tp_rank", default=0)),
            ep_size=ep_size,
            ep_rank=int(pick_config_value(parallel_config, "ep_rank", default=0)),
            enable_mega_moe=bool(pick_config_value(d, "enable_mega_moe", default=False)),
            mega_moe_context=d.get("mega_moe_context"),
            mega_moe_ccl_buffer_size=int(pick_config_value(d, "mega_moe_ccl_buffer_size", default=0)),
            mega_moe_num_max_tokens_per_rank=int(pick_config_value(d, "mega_moe_num_max_tokens_per_rank", default=0)),
            expert_parallel_degree=expert_parallel_degree,
            eplv2_sequence_parallel=eplv2_sp,
            eplv2_comm_mode=eplv2_comm_mode,
            eplv2_mc2_max_tokens_per_rank=eplv2_mc2_max_tokens,
            enable_flashcomm1=bool(pick_config_value(d, "enable_flashcomm1", default=False)),
            flashcomm1_min_prefill_tokens=int(pick_config_value(d, "flashcomm1_min_prefill_tokens", default=8192)),
            enable_mmrs_fusion=bool(pick_config_value(d, "enable_mmrs_fusion", default=False)),
            mmrs_comm_mode=str(pick_config_value(d, "mmrs_comm_mode", default="aiv")),
            layers_to_capture=tuple(
                int(layer_id) for layer_id in pick_config_value(d, "layers_to_capture", default=[])
            ),
        )

    def validate(self) -> None:
        if self.flashcomm1_min_prefill_tokens < 0:
            raise ValueError("flashcomm1_min_prefill_tokens must be nonnegative")
        if (
            self.enable_flashcomm1
            and self.enable_mmrs_fusion
            and self.mmrs_comm_mode not in ("aiv", "ai_cpu", "none", "")
        ):
            raise ValueError("mmrs_comm_mode must be aiv, ai_cpu, or none")
        if self.hidden_size <= 0 or self.n_heads <= 0 or self.n_kv_heads <= 0 or self.n_layers <= 0:
            raise ValueError("invalid Qwen3.5 model dimensions")
        if min(self.tp_size, self.dp_size, self.moe_tp_size, self.ep_size) <= 0:
            raise ValueError("parallel sizes must be positive")
        if self.tp_size * self.dp_size != self.world_size:
            raise ValueError("world_size must equal tp_size * dp_size")
        if self.moe_tp_size * self.ep_size != self.world_size:
            raise ValueError("world_size must equal moe_tp_size * ep_size")
        if not 0 <= self.dp_rank < self.dp_size:
            raise ValueError("dp_rank must be in [0, dp_size)")
        if not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("tp_rank must be in [0, tp_size)")
        if not 0 <= self.moe_tp_rank < self.moe_tp_size:
            raise ValueError("moe_tp_rank must be in [0, moe_tp_size)")
        if not 0 <= self.ep_rank < self.ep_size:
            raise ValueError("ep_rank must be in [0, ep_size)")
        for name, count in (
            ("hidden size", self.hidden_size),
            ("attention heads", self.n_heads),
            ("linear key heads", self.linear_num_key_heads),
            ("linear value heads", self.linear_num_value_heads),
            ("dense intermediate size", self.intermediate_size),
            ("vocabulary size", self.vocab_size),
        ):
            if count % self.tp_size:
                raise ValueError(f"{name} must be divisible by tp_size")
        if self.n_kv_heads >= self.tp_size:
            if self.n_kv_heads % self.tp_size:
                raise ValueError("KV heads must be divisible by tp_size when KV heads are sharded")
        elif self.tp_size % self.n_kv_heads:
            raise ValueError("tp_size must be divisible by KV heads when KV heads are replicated")
        if self.decoder_sparse_step <= 0:
            raise ValueError("decoder_sparse_step must be positive")
        if self.num_experts:
            if self.num_experts_per_tok <= 0:
                raise ValueError("num_experts_per_tok must be positive for MoE")
            if self.num_experts % self.ep_size:
                raise ValueError("num_experts must be divisible by ep_size")
            if self.moe_intermediate_size <= 0:
                raise ValueError("moe_intermediate_size must be positive for MoE")
            if self.moe_intermediate_size % self.moe_tp_size:
                raise ValueError("moe_intermediate_size must be divisible by moe_tp_size")
            if self.shared_expert_intermediate_size <= 0:
                raise ValueError("shared_expert_intermediate_size must be positive for Qwen3.5 MoE")
            if self.shared_expert_intermediate_size % self.tp_size:
                raise ValueError("shared_expert_intermediate_size must be divisible by tp_size")
        if self.expert_parallel_degree not in (0, 1, 2):
            raise ValueError("expert_parallel_degree must be 0, 1, or 2")
        if self.expert_parallel_degree == 2 and self.num_experts > 0 and not self.enable_mega_moe:
            if self.ep_size <= 1 or self.moe_tp_size != 1 or self.ep_size != self.world_size:
                raise ValueError("Qwen3.5 EPLv2 requires ep_size == world_size > 1 and moe_tp_size == 1")
            if self.eplv2_comm_mode not in ("auto", "mc2", "alltoall"):
                raise ValueError("Qwen3.5 EPLv2 communication mode must be auto, mc2, or alltoall")
            if not 0 < self.eplv2_mc2_max_tokens_per_rank <= 512:
                raise ValueError("eplv2_mc2_max_tokens_per_rank must be in [1, 512]")
        if self.enable_mega_moe:
            if self.num_experts <= 0 or self.tp_size <= 1 or self.dp_size <= 1:
                raise ValueError("MegaMoe token ownership requires MoE, TP > 1 and DP > 1")
            if self.moe_tp_size != 1 or self.ep_size != self.world_size:
                raise ValueError("MegaMoe token ownership requires MoE-TP = 1 and EP = world_size")
            if self.mega_moe_context is None:
                raise ValueError("MegaMoe token ownership requires a communication context")
            if self.mega_moe_ccl_buffer_size <= 0 or self.mega_moe_num_max_tokens_per_rank <= 0:
                raise ValueError("MegaMoe token ownership requires positive communication capacities")

    def is_moe_layer(self, layer_id: int) -> bool:
        return (
            self.num_experts > 0
            and (layer_id + 1) % self.decoder_sparse_step == 0
            and layer_id not in self.mlp_only_layers
        )

    def head_split(self) -> tuple[int, int]:
        return gqa_head_split(self.n_heads, self.n_kv_heads, self.tp_size)


class Qwen3_5Model(nn.Module):
    supports_layerwise_kv_load = True
    _comm_policy: Eplv2CommPolicy | None = None

    def __init__(self, cfg: Qwen3_5Config, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self._comm_policy: Eplv2CommPolicy | None = None
        if device.type in ("npu", "privateuseone"):
            builders: list[ExecutionMetadataBuilder] = []
            if cfg.enable_flashcomm1 and cfg.num_experts == 0 and cfg.tp_size > 1:
                builders.append(
                    FlashComm1MetadataBuilder(
                        cfg.tp_size,
                        cfg.tp_rank,
                        cfg.flashcomm1_min_prefill_tokens,
                        enable_mmrs_fusion=cfg.enable_mmrs_fusion,
                        mmrs_comm_mode=cfg.mmrs_comm_mode,
                    )
                )
            if "linear_attention" in cfg.layer_types:
                from xllm.python.layers.npu.qwen3_5.gdn_metadata_builder import Qwen3_5GdnMetadataBuilder

                if cfg.dtype != torch.bfloat16:
                    raise NotImplementedError("Qwen3.5 MegaGdn supports BF16 model weights only")
                builders.append(Qwen3_5GdnMetadataBuilder(cfg))
            if cfg.enable_mega_moe:
                from xllm.python.layers.npu.mega_moe_metadata_builder import TokenOwnerMegaMoeMetadataBuilder

                builders.append(TokenOwnerMegaMoeMetadataBuilder(cfg))
            elif cfg.expert_parallel_degree == 2 and cfg.num_experts > 0:
                self._comm_policy = Eplv2CommPolicy.from_geometry(
                    cfg.hidden_size,
                    cfg.num_experts,
                    cfg.ep_size,
                    cfg.num_experts_per_tok,
                    int(os.getenv("HCCL_BUFFSIZE", "200")),
                    cfg.eplv2_mc2_max_tokens_per_rank,
                    cfg.eplv2_comm_mode,
                )
                self.graph_capture_token_limit = (
                    0 if self._comm_policy.mode == "alltoall" else self._comm_policy.mc2_capacity * cfg.tp_size
                )
                builders.append(Eplv2MetadataBuilder(cfg.dp_size, cfg.dp_rank))
            dcp_group = distributed.dcp_group(device)
            if dcp_group is not None and dcp_group.size() > 1:
                from xllm.python.attention.dense_dcp_metadata_builder import DenseDcpMetadataBuilder

                builders.append(DenseDcpMetadataBuilder(dcp_group.size(), dcp_group.rank()))
            if builders:
                self.execution_metadata_builders = tuple(builders)
        if cfg.hidden_size % cfg.tp_size:
            raise ValueError("hidden_size must be divisible by tp_size")
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size // cfg.tp_size,
            cfg.tp_size,
            dtype=cfg.dtype,
            device=device,
        )
        rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        self.rotary = PartialRotaryEmbedding(
            cfg.head_dim,
            rotary_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            cfg.dtype,
            device,
            mrope_section=cfg.rope_scaling_mrope_section,
            mrope_interleaved=cfg.rope_scaling_mrope_interleaved,
        )
        decoder_layer_cls = get_qwen3_5_decoder_layer_class(device)
        if self._comm_policy is not None:
            layer_list = [
                decoder_layer_cls(cfg, i, device, self.rotary, comm_policy=self._comm_policy)
                for i in range(cfg.n_layers)
            ]
        else:
            layer_list = [decoder_layer_cls(cfg, i, device, self.rotary) for i in range(cfg.n_layers)]
        self.layers = cast(Sequence[Qwen3_5DecoderLayer], nn.ModuleList(layer_list))
        self._use_fused_mrope = any(
            layer.layer_type == "full_attention" and layer.self_attn.use_fused_qkv for layer in self.layers
        )
        self.norm = decoder_layer_cls.normalization_cls(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            dtype=cfg.dtype,
            device=device,
        )
        self.aux_hidden_capture = AuxHiddenCapture(cfg.layers_to_capture)

    def _plan_eplv2_layout(self, hidden: torch.Tensor) -> tuple[TokenParallelLayout, torch.Tensor]:
        assert self._comm_policy is not None
        context = get_forward_context_or_none()
        metadata = context.metadata if context is not None else None
        counts = getattr(metadata, "dp_execution_token_counts", None)
        rows = hidden.shape[0]
        layout = TokenParallelLayout.from_dp(
            rows,
            self.cfg.tp_size,
            self.cfg.tp_rank,
            self.cfg.dp_size,
            self.cfg.dp_rank,
            counts,
        )
        execution_metadata = get_execution_context(Eplv2Metadata) if context is not None else None
        if not isinstance(execution_metadata, Eplv2Metadata):
            raise ValueError("Qwen3.5 EPLv2 requires Eplv2Metadata with an active-token mask")
        mask = execution_metadata.local_token_mask
        if mask.shape != (rows,) or mask.dtype != torch.bool or mask.device != hidden.device:
            raise ValueError("Qwen3.5 EPLv2 active-token mask must match local execution rows")
        graph = in_acl_graph() or getattr(context, "execution_state", None) is not None
        backend = self._comm_policy.select(layout.dispatch_tokens, graph=graph)
        return replace(layout, routed_backend=backend), layout.shard(mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mrope_cos_sin = self.rotary.build_mrope_cos_sin(positions) if self._use_fused_mrope else None
        hidden = self.embed_tokens(input_ids) if input_embedding is None else input_embedding
        flash_comm1 = get_flash_comm1_context()
        eplv2_layout: TokenParallelLayout | None = None
        eplv2_mask: torch.Tensor | None = None
        if (
            self._comm_policy is not None
            and self.cfg.eplv2_sequence_parallel
            and all(self.cfg.is_moe_layer(i) for i in range(self.cfg.n_layers))
        ):
            eplv2_layout, eplv2_mask = self._plan_eplv2_layout(hidden)
        if flash_comm1 is not None:
            hidden = flash_comm1.shard(hidden)
        elif eplv2_layout is not None:
            hidden = eplv2_layout.shard(hidden)
        residual: torch.Tensor | None = None
        aux_hidden_buffer = self.aux_hidden_capture.create_buffer(hidden)
        for layer_id, layer in enumerate(self.layers):
            if eplv2_layout is not None:
                hidden, residual = layer(
                    hidden,
                    residual,
                    positions,
                    mrope_cos_sin,
                    output_layout=eplv2_layout,
                    token_mask=eplv2_mask,
                )
            else:
                hidden, residual = layer(hidden, residual, positions, mrope_cos_sin)
            self.aux_hidden_capture.capture_layer(layer_id, hidden, residual, aux_hidden_buffer)
            record_layer_event(layer_id)
        hidden, _ = self.norm(hidden, residual)
        if eplv2_layout is not None:
            hidden = eplv2_layout.gather(hidden)
            if aux_hidden_buffer is not None:
                aux_hidden_buffer = eplv2_layout.gather(aux_hidden_buffer)
        elif flash_comm1 is not None:
            hidden = flash_comm1.gather(hidden)
            if aux_hidden_buffer is not None:
                aux_hidden_buffer = flash_comm1.gather(aux_hidden_buffer)
        return self.aux_hidden_capture.finalize(hidden, aux_hidden_buffer)


class Qwen3_5ForCausalLM(PyModelBase):
    model_cls: type[Qwen3_5Model] = Qwen3_5Model
    model: Qwen3_5Model
    lm_head: ColumnParallelLinear

    def __init__(self, config: dict[str, Any], parallel_config: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.cfg = Qwen3_5Config.from_dict(config, parallel_config)
        self.cfg.validate()
        self.model = self.model_cls(self.cfg, device)  # pyright: ignore[reportIncompatibleVariableOverride]
        self.lm_head = ColumnParallelLinear(  # pyright: ignore[reportIncompatibleVariableOverride]
            self.cfg.hidden_size,
            self.cfg.vocab_size // self.cfg.tp_size,
            self.cfg.tp_size,
            gather_output=True,
            dtype=self.cfg.dtype,
            device=device,
        )

    def load_weights(self, state_dicts: Sequence[StateDictLike]) -> None:
        all_weights = ScopedWeightLoader(
            state_dicts,
            src_prefixes=("model.language_model.", "model.", ""),
        )
        context = ParallelLoadContext.from_config(self.cfg)
        load_causal_lm_weights(
            self.model,
            self.lm_head.weight,
            all_weights,
            context,
            tie_word_embeddings=self.cfg.tie_word_embeddings,
            embed_fallback=True,
        )

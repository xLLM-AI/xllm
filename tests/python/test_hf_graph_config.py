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

"""Check the ModelArgs boundary against the corresponding Transformers models."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import (
    AutoConfig,
    DeepseekV4Config,
    Glm5NextTextConfig,
    GlmMoeDsaConfig,
    MiniMaxM3VLTextConfig,
    PretrainedConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
)

from xllm.python.model_config import ModelRuntime, is_qwen_moe_layer, model_args
from xllm.python.models.deepseek_ocr import deepseek_ocr_config
from xllm.python.models.deepseek_v4 import deepseek_v4_config
from xllm.python.models.glm5_2 import attention_weight_shard, glm52_config
from xllm.python.models.glm5_next import glm5_next_config, is_dsa
from xllm.python.models.glm5_next_vl import glm5_next_vision_config
from xllm.python.models.minimax_m3 import minimax_m3_config
from xllm.python.models.qwen2 import qwen2_config
from xllm.python.models.qwen3 import Qwen3ForCausalLM
from xllm.python.models.qwen3_5 import qwen3_5_config
from xllm.python.models.qwen3_moe import qwen3_moe_config, validate_qwen3_moe_config
from xllm.python.models.qwen3_vl import qwen3_vl_text_config, qwen3_vl_vision_config


def test_graph_accepts_transformers_config_and_separates_runtime() -> None:
    config = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        head_dim=16,
        vocab_size=128,
        max_position_embeddings=64,
        dtype=torch.float32,
    )
    graph = Qwen3ForCausalLM(config, {"tp_size": 2, "tp_rank": 1}, torch.device("cpu"))
    assert type(graph.cfg) is Qwen3Config
    assert graph.cfg.num_hidden_layers == len(graph.model.layers) == 1
    assert graph.model.layers[0].self_attn.num_heads == 2
    assert graph.runtime.parallel.tp_rank == 1
    assert "tp_rank" not in graph.cfg.to_dict()
    assert "tp_rank" not in config.to_dict()


def test_glm_draft_rebuilds_target_schedules_at_runtime_depth() -> None:
    config = {
        "n_layers": 4,
        "n_heads": 16,
        "num_attention_heads": 32,
        "num_experts": 128,
        "n_routed_experts": 256,
        "indexer_types": ["full"] * 78,
        "mlp_layer_types": [],
        "index_topk_pattern": "FSFS",
        "first_k_dense_replace": 0,
        "rope_scaling": -1,
        "rope_scaling_factor": 0,
        "tp_size": 8,
        "torch_dtype": "float16",
        "mega_moe_context": torch.zeros(1),
    }
    cfg = glm52_config(config)
    runtime = ModelRuntime.from_args(config, {"tp_size": 2, "tp_rank": 1})
    assert runtime.mega_moe_context is config["mega_moe_context"]
    assert "mega_moe_context" not in cfg.to_dict()
    assert "tp_size" not in cfg.to_dict()
    restored = GlmMoeDsaConfig.from_dict(json.loads(cfg.to_json_string()))
    expected = AutoConfig.for_model(
        "glm_moe_dsa", num_hidden_layers=4, index_topk_pattern="FSFS", first_k_dense_replace=0
    )
    assert type(cfg) is GlmMoeDsaConfig
    assert restored.indexer_types == cfg.indexer_types == expected.indexer_types
    assert cfg.mlp_layer_types == expected.mlp_layer_types
    assert cfg.num_attention_heads == 16
    assert cfg.n_routed_experts == 256
    assert cfg.rope_scaling_factor == 1
    assert cfg.dtype is torch.float16
    assert attention_weight_shard(runtime.parallel) == (2, 1)


@pytest.mark.parametrize("factory", [qwen2_config, deepseek_ocr_config])
def test_gqa_falls_back_to_full_query_head_width(factory: Callable[[dict[str, Any]], PretrainedConfig]) -> None:
    cfg = factory({"hidden_size": 2560, "n_heads": 32, "sliding_window": None})
    assert cfg.num_key_value_heads == cfg.num_attention_heads == 32
    assert cfg.head_dim == 80
    assert not cfg.sliding_window


def test_qwen_moe_preserves_routing_schedule_and_expert_topology() -> None:
    cfg = qwen3_moe_config(
        {
            "n_layers": 4,
            "n_routed_experts": 16,
            "num_experts_per_token": 2,
            "moe_intermediate_size": 512,
            "decoder_sparse_step": 2,
            "mlp_only_layers": [1],
        },
    )
    parallel = ModelRuntime.from_args(
        {}, {"tp_size": 2, "dp_size": 2, "moe_tp_size": 2, "moe_tp_rank": 1, "ep_size": 2}
    ).parallel
    validate_qwen3_moe_config(cfg, parallel)
    assert (cfg.num_experts, cfg.num_experts_per_tok) == (16, 2)
    assert [i for i in range(cfg.num_hidden_layers) if is_qwen_moe_layer(cfg, i)] == [3]
    assert (parallel.ep_size, parallel.moe_tp_size, parallel.moe_tp_rank) == (2, 2, 1)


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_hybrid_text_dispatch_preserves_checkpoint_rope(model_type: str) -> None:
    text = {
        "num_hidden_layers": 6,
        "full_attention_interval": 3,
        "rope_parameters": {"rope_theta": 5000000.0, "mrope_section": [11, 11, 10]},
    }
    config = {"model_type": model_type, "text_config": text}
    before = deepcopy(config)
    cfg = qwen3_5_config(model_args(config))
    parallel = ModelRuntime.from_args(config, {"tp_size": 2, "dp_size": 2}).parallel
    reference = Qwen3_5MoeTextConfig if model_type == "qwen3_5_moe" else Qwen3_5TextConfig
    assert type(cfg) is reference
    hf = reference(**deepcopy(text))
    assert cfg.layer_types == hf.layer_types
    restored = qwen3_5_config(model_args(hf))
    assert isinstance(restored, reference)
    assert restored.layer_types == cfg.layer_types
    assert restored.rope_parameters["mrope_section"] == cfg.rope_parameters["mrope_section"] == [11, 11, 10]
    assert restored.rope_parameters["rope_theta"] == cfg.rope_parameters["rope_theta"] == 5000000.0
    assert parallel.world_size == parallel.moe_tp_size == 4
    assert config == before


def test_glm_next_flat_vision_does_not_inherit_text_bias_or_zero_clamp() -> None:
    config = {
        "n_layers": 2,
        "attention_bias": False,
        "swiglu_limit": 0.0,
        "mm_hidden_size": 1024,
        "mm_num_hidden_layers": 24,
        "mm_projection_dim": 4096,
        "linear_attn_config": {"num_heads": 32, "head_dim": 64, "full_attn_layers": [0]},
    }
    text = glm5_next_config(config)
    vision = glm5_next_vision_config(config)
    assert isinstance(text, Glm5NextTextConfig)
    assert is_dsa(text, 0) and not is_dsa(text, 1)
    assert (text.linear_num_heads, text.linear_head_dim) == (32, 64)
    assert not text.attention_bias and vision.attention_bias
    assert vision.swiglu_limit == 10.0
    assert (vision.depth, vision.out_hidden_size) == (24, 4096)


def test_qwen_vl_reads_separate_text_and_vision_sections() -> None:
    config = {
        "text_config": {"hidden_size": 4096, "rope_parameters": {"mrope_section": [24, 20, 20]}},
        "vision_config": {"depth": 12, "hidden_size": 768, "out_hidden_size": 4096},
        "mm_num_hidden_layers": 8,
    }
    text = qwen3_vl_text_config(model_args(config))
    vision = qwen3_vl_vision_config(config)
    assert text.rope_parameters["mrope_section"] == [24, 20, 20]
    assert vision.hidden_size == 768
    assert vision.depth == 8
    assert vision.out_hidden_size == text.hidden_size == 4096


def test_deepseek_v4_reads_transformers_compression_and_hash_layout() -> None:
    hf = DeepseekV4Config(num_hidden_layers=3, compress_ratios=[0, 4, 128], num_hash_layers=1)
    cfg = deepseek_v4_config(model_args(hf))
    assert isinstance(cfg, DeepseekV4Config)
    restored = deepseek_v4_config(cfg.to_dict())
    assert cfg.compress_ratios == restored.compress_ratios == [1, 4, 128]
    assert cfg.mlp_layer_types == hf.mlp_layer_types == ["hash_moe", "moe", "moe"]
    assert cfg.qk_rope_head_dim == hf.qk_rope_head_dim


def test_minimax_preserves_distinct_dense_and_routed_widths(tmp_path: Path) -> None:
    text = {
        "moe_layer_freq": [0, 1],
        "use_gemma_norm": True,
        "qk_norm_type": "per_head",
        "use_routing_bias": True,
        "swiglu_alpha": 1.702,
        "sparse_attention_config": {
            "use_sparse_attention": True,
            "sparse_block_size": 128,
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_score_type": "max",
            "sparse_disable_index_value": [False, True],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}), encoding="utf-8")
    args = {
        "model_path": str(tmp_path),
        "n_layers": 2,
        "n_heads": 64,
        "n_kv_heads": 4,
        "head_dim": 128,
        "hidden_size": 6144,
        "indexer_enabled_layers": [False, True],
        "index_n_heads": 4,
        "index_head_dim": 128,
        "index_topk": 16,
        "use_qk_norm": True,
        "attention_bias": False,
        "hidden_act": "swigluoai",
        "scoring_func": "sigmoid",
        "moe_intermediate_size": 3072,
        "intermediate_size": 12288,
        "shared_expert_intermediate_size": 3072,
        "n_shared_experts": 1,
        "n_routed_experts": 128,
        "num_experts_per_tok": 4,
        "routed_scaling_factor": 2.0,
        "swiglu_limit": 7.0,
        "vocab_size": 200064,
        "tie_word_embeddings": False,
        "rotary_dim": 64,
        "rope_theta": 5000000.0,
        "max_position_embeddings": 524288,
        "rms_norm_eps": 1e-6,
    }
    cfg = minimax_m3_config(args)
    assert isinstance(cfg, MiniMaxM3VLTextConfig)
    assert cfg.dense_intermediate_size == 12288 and cfg.intermediate_size == 3072
    assert cfg.mlp_layer_types == ["dense", "sparse"]
    assert cfg.layer_types == ["full_attention", "minimax_m3_sparse"]
    assert cfg.num_experts == 128
    restored = minimax_m3_config(cfg)
    assert restored.mlp_layer_types == cfg.mlp_layer_types
    assert restored.layer_types == cfg.layer_types
    assert restored.dense_intermediate_size == cfg.dense_intermediate_size

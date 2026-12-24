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

from typing import Any

import pytest
import torch

from xllm.python.models.kimi_k3 import KimiK3Config


def _model_args() -> dict[str, Any]:
    return {
        "model_type": "kimi_k3",
        "dtype": torch.bfloat16,
        "hidden_size": 7168,
        "n_layers": 93,
        "n_heads": 96,
        "n_kv_heads": 96,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 23 + ["full_attention"],
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "head_dim": 192,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": True,
        "attn_output_gate": True,
        "linear_num_key_heads": 96,
        "linear_key_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "linear_lower_bound": -5.0,
        "linear_use_full_rank_gate": True,
        "mamba_ssm_dtype": "",
    }


def test_kimi_k3_uses_planned_attention_layers() -> None:
    config = KimiK3Config.from_dict(_model_args(), {"tp_size": 2, "tp_rank": 1})
    assert config.n_layers == 93
    assert sum(config.is_kda(i) for i in range(config.n_layers)) == 69
    assert config.is_kda(90)
    assert not config.is_kda(91)
    assert not config.is_kda(92)
    assert config.dtype == torch.bfloat16
    assert config.mla_use_nope and config.mla_use_output_gate
    assert (config.qk_nope_head_dim, config.qk_rope_head_dim, config.head_dim) == (128, 64, 192)
    assert (config.kda_num_heads, config.kda_head_dim, config.short_conv_kernel_size) == (96, 128, 4)
    assert config.use_full_rank_gate


def test_kimi_k3_preserves_nonperiodic_layer_order() -> None:
    args = _model_args()
    args.update(
        n_layers=4,
        layer_types=["full_attention", "linear_attention", "linear_attention", "full_attention"],
        full_attention_interval=2,
        linear_num_key_heads=8,
        linear_key_head_dim=64,
        linear_conv_kernel_dim=3,
        linear_lower_bound=-3.0,
        mamba_ssm_dtype="float32",
    )
    config = KimiK3Config.from_dict(args, {})
    assert [config.is_kda(i) for i in range(4)] == [False, True, True, False]
    assert (config.kda_num_heads, config.kda_head_dim, config.short_conv_kernel_size) == (8, 64, 3)
    assert config.gate_lower_bound == -3.0
    assert config.mamba_ssm_dtype == "float32"


@pytest.mark.parametrize("layers", [[], ["linear_attention"], ["full_attention", "deepseek_sparse_attention"]])
def test_kimi_k3_rejects_invalid_resolved_layers(layers: list[str]) -> None:
    args = _model_args()
    args.update(n_layers=2, layer_types=layers, full_attention_interval=2)
    with pytest.raises(ValueError, match="layer_types"):
        KimiK3Config.from_dict(args, {})

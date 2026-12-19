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

from types import MethodType, SimpleNamespace
from typing import cast

import pytest
import torch
from transformers import PretrainedConfig

from xllm.python.model_config import ModelRuntime
from xllm.python.model_loader import W8A8WeightLoader
from xllm.python.model_loader.sharding import shard_tensor
from xllm.python.models import deepseek_v4 as deepseek_v4_module
from xllm.python.models.deepseek_v4 import DeepseekV4ForCausalLM, DeepseekV4MoE

# Quantization buffers that _load_dsv4_moe resolves via owner.get_buffer.
_MOE_QUANT_BUFFER_NAMES = [
    "experts_w13_scale",
    "experts_w13_scale_second",
    "experts_w2_scale",
    "experts_w2_scale_second",
    "experts_w13_scale_bias",
    "experts_w2_scale_bias",
]


@pytest.mark.parametrize(("window", "rows"), [("32", 250), ("64", 614), ("200", 2161), ("512", 5711), (None, 2161)])
def test_fused_mc2_dispatch_window(window: str | None, rows: int, monkeypatch: pytest.MonkeyPatch) -> None:
    if window is None:
        monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    else:
        monkeypatch.setenv("HCCL_BUFFSIZE", window)
    assert deepseek_v4_module._dispatch_ffn_combine_row_limit(hidden_size=5120, topk=6) == rows


class _StubDeepseekV4MoE(DeepseekV4MoE):
    def __init__(
        self,
        cfg: SimpleNamespace,
        *,
        moe_tp_size: int = 1,
        moe_tp_rank: int = 0,
        start_expert_id: int = 0,
        num_experts_per_rank: int = 1,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.cfg = cast("PretrainedConfig", cfg)
        self.runtime = ModelRuntime.from_args(vars(cfg), vars(cfg))
        self.tid2eid = torch.nn.Parameter(torch.empty(0, dtype=torch.int32), requires_grad=False)
        self.moe_tp_size = moe_tp_size
        self.moe_tp_rank = moe_tp_rank
        self.start_expert_id = start_expert_id
        self.num_experts_per_rank = num_experts_per_rank
        self.w4a8_dynamic = False
        self.pretranspose_w8a8_weights = False
        self.process_calls = 0
        for name in ("experts_w13", "experts_w2"):
            self.register_parameter(
                name,
                torch.nn.Parameter(torch.empty(0, dtype=torch.int8), requires_grad=False),
            )
        for name in _MOE_QUANT_BUFFER_NAMES:
            self.register_buffer(name, torch.empty(0))

    def process_weights_after_loading(self) -> None:
        self.process_calls += 1


def test_moe_loader_uses_native_projection_names_and_local_expert_range() -> None:
    prefix = "layers.0.mlp."
    expert_prefix = prefix + "experts.3."
    shared_prefix = prefix + "shared_experts."
    tensors = {
        prefix + "gate.weight": torch.arange(6).reshape(2, 3),
        prefix + "gate.tid2eid.weight": torch.arange(2),
        prefix + "experts.0.gate_proj.weight": torch.empty(4, 3, dtype=torch.int8),
        expert_prefix + "gate_proj.weight": torch.arange(12, dtype=torch.int8).reshape(4, 3),
        expert_prefix + "up_proj.weight": torch.arange(12, 24, dtype=torch.int8).reshape(4, 3),
        expert_prefix + "down_proj.weight": torch.arange(12, dtype=torch.int8).reshape(3, 4),
        expert_prefix + "gate_proj.weight_scale": torch.ones(4, 1),
        expert_prefix + "up_proj.weight_scale": torch.ones(4, 1),
        expert_prefix + "down_proj.weight_scale": torch.ones(3, 1),
        shared_prefix + "gate_proj.weight": torch.arange(12, dtype=torch.int8).reshape(4, 3),
        shared_prefix + "up_proj.weight": torch.arange(12, 24, dtype=torch.int8).reshape(4, 3),
        shared_prefix + "down_proj.weight": torch.arange(12, dtype=torch.int8).reshape(3, 4),
    }

    copied: dict[str, torch.Tensor] = {}
    loader = SimpleNamespace(
        has=tensors.__contains__,
        get_tensor=tensors.__getitem__,
        shard=lambda tensor, dim, world=2, rank=1, contiguous=True: shard_tensor(
            tensor, dim, rank, world, contiguous=contiguous
        ),
        copy_in=copied.__setitem__,
    )
    mlp = _StubDeepseekV4MoE(
        SimpleNamespace(moe_intermediate_size=4, hidden_size=3),
        moe_tp_size=2,
        moe_tp_rank=1,
        start_expert_id=3,
        num_experts_per_rank=1,
    )

    DeepseekV4ForCausalLM._load_dsv4_moe(mlp, cast("W8A8WeightLoader", loader), "layers.0.", 0)

    torch.testing.assert_close(copied["model.layers.0.mlp.tid2eid"], tensors[prefix + "gate.tid2eid.weight"])
    torch.testing.assert_close(
        mlp.experts_w13[0],
        torch.cat([tensors[expert_prefix + "gate_proj.weight"][2:], tensors[expert_prefix + "up_proj.weight"][2:]]),
    )
    torch.testing.assert_close(
        copied["model.layers.0.mlp.shared_experts.gate_up_proj.weight"],
        torch.cat(
            [
                tensors[shared_prefix + "gate_proj.weight"][2:],
                tensors[shared_prefix + "up_proj.weight"][2:],
            ]
        ),
    )
    torch.testing.assert_close(
        copied["model.layers.0.mlp.shared_experts.down_proj.weight"],
        tensors[shared_prefix + "down_proj.weight"][:, 2:],
    )


@pytest.mark.parametrize("gate_location", ["nested", "layer"])
@pytest.mark.parametrize("module_name", ["ffn", "mlp"])
@pytest.mark.parametrize(
    ("gate_name", "up_name", "down_name"),
    [
        ("gate_proj", "up_proj", "down_proj"),
        ("w1", "w3", "w2"),
    ],
)
def test_load_weights_reaches_routed_expert_aliases(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    gate_location: str,
    gate_name: str,
    up_name: str,
    down_name: str,
) -> None:
    prefix = f"layers.0.{module_name}."
    expert_prefix = prefix + "experts.0."
    gate_prefix = prefix + "gate." if gate_location == "nested" else "layers.0.gate."
    tensors = dict.fromkeys(
        ("embed.weight", "norm.weight", "lm_head.weight", "hc_head_fn", "hc_head_base", "hc_head_scale"),
        torch.zeros(1),
    )
    tensors.update(
        {
            gate_prefix + "weight": torch.arange(6).reshape(2, 3),
            gate_prefix + "tid2eid": torch.arange(2),
            expert_prefix + gate_name + ".weight": torch.arange(12, dtype=torch.int8).reshape(4, 3),
            expert_prefix + up_name + ".weight": torch.arange(12, 24, dtype=torch.int8).reshape(4, 3),
            expert_prefix + down_name + ".weight": torch.arange(12, dtype=torch.int8).reshape(3, 4),
            expert_prefix + gate_name + ".weight_scale": torch.ones(4, 1),
            expert_prefix + up_name + ".weight_scale": torch.ones(4, 1),
            expert_prefix + down_name + ".weight_scale": torch.ones(3, 1),
        }
    )

    class FakeWeightLoader(W8A8WeightLoader):
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.tp_size = 1
            self.tp_rank = 0

        def has(self, name: str) -> bool:
            return name in tensors

        def get_tensor(self, name: str) -> torch.Tensor:
            return tensors[name]

        def copy_in(self, name: str, tensor: torch.Tensor) -> None:
            pass

    monkeypatch.setattr(deepseek_v4_module, "W8A8WeightLoader", FakeWeightLoader)

    mlp = _StubDeepseekV4MoE(SimpleNamespace(moe_intermediate_size=4, hidden_size=3))
    owner = SimpleNamespace(
        cfg=SimpleNamespace(num_hidden_layers=1),
        runtime=ModelRuntime(),
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=None, mlp=mlp)]),
        _load_dsv4_attention=lambda *_args: None,
        _load_dsv4_moe=DeepseekV4ForCausalLM._load_dsv4_moe,
    )
    owner._load_dsv4_decoder_layer = MethodType(DeepseekV4ForCausalLM._load_dsv4_decoder_layer, owner)

    DeepseekV4ForCausalLM.load_weights(cast("DeepseekV4ForCausalLM", owner), [])

    torch.testing.assert_close(
        mlp.experts_w13[0],
        torch.cat(
            [
                tensors[expert_prefix + gate_name + ".weight"],
                tensors[expert_prefix + up_name + ".weight"],
            ]
        ),
    )
    assert mlp.process_calls == 1


def _minimal_moe_loader_state(tensors: dict[str, torch.Tensor]) -> tuple[_StubDeepseekV4MoE, W8A8WeightLoader]:
    copied: dict[str, torch.Tensor] = {}
    loader = SimpleNamespace(
        has=tensors.__contains__,
        get_tensor=tensors.__getitem__,
        shard=lambda tensor, dim, world=None, rank=None: tensor,
        copy_in=copied.__setitem__,
    )
    mlp = _StubDeepseekV4MoE(SimpleNamespace(moe_intermediate_size=4, hidden_size=4))
    return mlp, cast("W8A8WeightLoader", loader)


@pytest.mark.parametrize(
    ("gate_weight", "error"),
    [
        (torch.ones(4, 4), "must be a two-dimensional INT8 tensor"),
        (torch.ones(3, 4, dtype=torch.int8), "rows must match"),
        (torch.ones(4, 3, dtype=torch.int8), "input width 4"),
    ],
)
def test_moe_loader_rejects_invalid_quantized_weight_layout(
    gate_weight: torch.Tensor,
    error: str,
) -> None:
    prefix = "layers.0.mlp."
    expert_prefix = prefix + "experts.0."
    tensors = {
        prefix + "gate.weight": torch.ones(2, 4),
        prefix + "gate.tid2eid": torch.arange(2),
        expert_prefix + "gate_proj.weight": gate_weight,
        expert_prefix + "up_proj.weight": torch.ones(4, 4, dtype=torch.int8),
        expert_prefix + "down_proj.weight": torch.ones(4, 4, dtype=torch.int8),
    }
    mlp, loader = _minimal_moe_loader_state(tensors)

    with pytest.raises(ValueError, match=error):
        DeepseekV4ForCausalLM._load_dsv4_moe(mlp, loader, "layers.0.", 0)


def test_moe_loader_rejects_missing_quantization_scale() -> None:
    prefix = "layers.0.mlp."
    expert_prefix = prefix + "experts.0."
    tensors = {
        prefix + "gate.weight": torch.ones(2, 4),
        prefix + "gate.tid2eid": torch.arange(2),
        expert_prefix + "gate_proj.weight": torch.ones(4, 4, dtype=torch.int8),
        expert_prefix + "up_proj.weight": torch.ones(4, 4, dtype=torch.int8),
        expert_prefix + "down_proj.weight": torch.ones(4, 4, dtype=torch.int8),
        expert_prefix + "gate_proj.weight_scale": torch.ones(4, 1),
        expert_prefix + "up_proj.weight_scale": torch.ones(4, 1),
    }
    mlp, loader = _minimal_moe_loader_state(tensors)

    with pytest.raises(KeyError, match=r"experts\.0\.down_proj\.weight_scale"):
        DeepseekV4ForCausalLM._load_dsv4_moe(mlp, loader, "layers.0.", 0)


def test_moe_loader_loads_packed_w4a8_expert_tensors() -> None:
    prefix = "layers.0.mlp."
    expert_prefix = prefix + "experts.0."
    tensors = {
        prefix + "gate.weight": torch.ones(2, 4),
        prefix + "gate.tid2eid": torch.arange(2),
        expert_prefix + "gate_proj.weight": torch.ones(2, 4, dtype=torch.int8),
        expert_prefix + "up_proj.weight": torch.ones(2, 4, dtype=torch.int8),
        expert_prefix + "down_proj.weight": torch.ones(2, 4, dtype=torch.int8),
        expert_prefix + "gate_proj.weight_scale": torch.ones(4, 1),
        expert_prefix + "up_proj.weight_scale": torch.ones(4, 1),
        expert_prefix + "down_proj.weight_scale": torch.ones(4, 1),
        expert_prefix + "gate_proj.weight_scale_second": torch.ones(4, 1),
        expert_prefix + "up_proj.weight_scale_second": torch.ones(4, 1),
        expert_prefix + "down_proj.weight_scale_second": torch.ones(4, 1),
        expert_prefix + "gate_proj.scale_bias": torch.ones(4, 1),
        expert_prefix + "up_proj.scale_bias": torch.ones(4, 1),
        expert_prefix + "down_proj.scale_bias": torch.ones(4, 1),
    }
    mlp, loader = _minimal_moe_loader_state(tensors)

    DeepseekV4ForCausalLM._load_dsv4_moe(mlp, loader, "layers.0.", 0)

    assert mlp.w4a8_dynamic
    assert mlp.get_parameter("experts_w13").shape == (1, 4, 4)
    assert mlp.get_parameter("experts_w2").shape == (1, 2, 4)
    for name, shape in (
        ("experts_w13_scale", (1, 8, 1)),
        ("experts_w13_scale_second", (1, 8, 1)),
        ("experts_w13_scale_bias", (1, 8, 1)),
        ("experts_w2_scale", (1, 4, 1)),
        ("experts_w2_scale_second", (1, 4, 1)),
        ("experts_w2_scale_bias", (1, 4, 1)),
    ):
        assert mlp.get_buffer(name).shape == shape


def test_moe_loader_rejects_packed_w4a8_with_odd_hidden_size() -> None:
    prefix = "layers.0.mlp."
    expert_prefix = prefix + "experts.0."
    tensors = {
        prefix + "gate.weight": torch.ones(2, 5),
        prefix + "gate.tid2eid": torch.arange(2),
        expert_prefix + "gate_proj.weight": torch.ones(2, 5, dtype=torch.int8),
        expert_prefix + "up_proj.weight": torch.ones(2, 5, dtype=torch.int8),
        expert_prefix + "down_proj.weight": torch.ones(2, 4, dtype=torch.int8),
    }
    mlp, loader = _minimal_moe_loader_state(tensors)
    mlp.cfg.hidden_size = 5

    with pytest.raises(ValueError, match="requires an even hidden size"):
        DeepseekV4ForCausalLM._load_dsv4_moe(mlp, loader, "layers.0.", 0)


def test_moe_loader_preserves_legacy_shared_up_projection_scale() -> None:
    prefix = "layers.0.ffn."
    expert_prefix = prefix + "experts.0."
    tensors = {
        prefix + "gate.weight": torch.ones(2, 4),
        prefix + "gate.tid2eid": torch.arange(2),
        expert_prefix + "w1.weight": torch.ones(4, 4, dtype=torch.int8),
        expert_prefix + "w3.weight": torch.full((4, 4), 2, dtype=torch.int8),
        expert_prefix + "w2.weight": torch.full((4, 4), 3, dtype=torch.int8),
        expert_prefix + "w1.weight_scale": torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
        expert_prefix + "w2.weight_scale": torch.ones(4, 1),
    }
    mlp, loader = _minimal_moe_loader_state(tensors)

    DeepseekV4ForCausalLM._load_dsv4_moe(mlp, loader, "layers.0.", 0)

    torch.testing.assert_close(
        mlp.get_buffer("experts_w13_scale")[0],
        torch.tensor([[1.0], [2.0], [3.0], [4.0], [1.0], [2.0], [3.0], [4.0]]),
    )

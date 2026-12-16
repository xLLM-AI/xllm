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

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.python.model_config_test_utils import split_parallel_config
from xllm.python.model_loader import QLinearWeightLoader, W8A8WeightLoader
from xllm.python.models import glm5_next


def _config(**overrides: object) -> glm5_next.Glm5NextConfig:
    values = dict(
        hidden_size=8,
        dtype=torch.float32,
        intermediate_size=16,
        moe_intermediate_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        n_shared_experts=1,
        n_layers=1,
        first_k_dense_replace=0,
    )
    values.update(overrides)
    return glm5_next.Glm5NextConfig.from_dict(*split_parallel_config(values))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ep_size": 3}, "n_routed_experts"),
        ({"ep_size": 0}, "ep parallel"),
        ({"ep_size": 2, "ep_rank": 2}, "ep parallel"),
        ({"moe_tp_size": 3}, "moe_intermediate_size"),
        ({"dp_rank": -1}, "dp parallel"),
        ({"tp_size": 2, "moe_tp_size": 1}, "TP-only MoE"),
        ({"tp_size": 2, "tp_rank": 1, "moe_tp_size": 2, "moe_tp_rank": 0}, "TP-only MoE"),
        ({"tp_size": 4, "ep_size": 2, "moe_tp_size": 1}, "must equal"),
        ({"expert_parallel_degree": 2}, "requires EP > 1"),
        ({"expert_parallel_degree": 3}, "must be 0, 1 or 2"),
        ({"enable_mega_moe": True}, "does not support enable_mega_moe"),
        ({"enable_fused_mc2": True}, "does not support enable_fused_mc2"),
    ],
)
def test_invalid_parallel_config(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_config_preserves_tp_defaults_and_nested_text_fields() -> None:
    text_config = {"num_attention_heads": 16}
    config = glm5_next.Glm5NextConfig.from_dict(
        {"text_config": text_config},
        {"tp_size": 4, "tp_rank": 3, "ep_size": 2, "moe_tp_size": 2, "moe_tp_rank": 1},
    )
    assert config.n_heads == text_config["num_attention_heads"]
    assert (config.tp_size, config.tp_rank) == (4, 3)
    assert (config.ep_size, config.moe_tp_size, config.moe_tp_rank) == (2, 2, 1)
    config = _config(tp_size=2, tp_rank=1)
    assert (config.moe_tp_size, config.moe_tp_rank) == (2, 1)


@pytest.mark.parametrize(
    "axes",
    [
        {"tp_size": 2, "tp_rank": 1},
        {"tp_size": 4, "tp_rank": 1, "ep_size": 2, "ep_rank": 0, "moe_tp_size": 2, "moe_tp_rank": 1},
        {
            "dp_size": 2,
            "dp_rank": 1,
            "tp_size": 2,
            "tp_rank": 1,
            "ep_size": 4,
            "ep_rank": 3,
            "moe_tp_size": 1,
            "moe_tp_rank": 0,
        },
    ],
)
def test_vl_nested_entry_merges_runtime_axes_before_moe_defaults(axes: dict[str, int]) -> None:
    from xllm.python.models.glm5_next_vl import Glm5NextVLModel

    config = {
        "dtype": "bfloat16",
        "linear_attn_config": None,
        "text_config": {"num_hidden_layers": 0, "linear_attn_config": {"short_conv_kernel_size": 3}},
        "vision_config": {"depth": 0},
        **axes,
    }
    model = Glm5NextVLModel(*split_parallel_config(config), torch.device("meta"))
    expected = glm5_next.Glm5NextConfig.from_dict(*split_parallel_config(config))
    for name in ("tp_size", "tp_rank", "dp_size", "dp_rank", "ep_size", "ep_rank", "moe_tp_size", "moe_tp_rank"):
        assert getattr(model.cfg, name) == getattr(expected, name)
    assert model.cfg.short_conv_kernel_size == 3


class _SharedExperts(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(hidden) * 3


@pytest.mark.parametrize(
    "dp_size,ep_size,moe_tp_size",
    [(1, 1, 1), (1, 1, 2), (1, 1, 8), (1, 2, 1), (1, 2, 2), (2, 1, 4), (2, 2, 2)],
)
def test_grouped_moe_collectives_and_local_range(
    monkeypatch: pytest.MonkeyPatch, dp_size: int, ep_size: int, moe_tp_size: int
) -> None:
    config = _config(
        tp_size=ep_size * moe_tp_size // dp_size,
        dp_size=dp_size,
        dp_rank=dp_size - 1,
        ep_size=ep_size,
        ep_rank=ep_size - 1,
        moe_tp_size=moe_tp_size,
    )
    layer = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
    layer.use_w8a8 = True
    layer.shared_experts = _SharedExperts()
    for name in ("experts_w13", "experts_w2", "experts_w13_scale", "experts_w2_scale"):
        setattr(layer, name, torch.empty(0))
    hidden = torch.randn(1, 2, config.hidden_size)
    calls = []

    def grouped_moe(inputs: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        assert inputs.shape[0] == (3 if dp_size == 2 else 2)
        assert kwargs["start_expert_id"] == layer.local_expert_start
        assert kwargs["num_total_experts"] == layer.num_experts
        assert kwargs["swiglu_limit"] == config.swiglu_limit
        calls.append("grouped")
        return torch.ones_like(inputs)

    def gather(inputs: torch.Tensor, counts: tuple[int, ...], rank: int) -> tuple[torch.Tensor, int]:
        assert counts == (1, 2)
        assert rank == 1
        calls.append("gather")
        return torch.cat((torch.zeros_like(inputs[:1]), inputs)), 1

    monkeypatch.setattr(glm5_next.kernels, "grouped_moe_with_selected_experts", grouped_moe, raising=False)
    monkeypatch.setattr(
        glm5_next.kernels,
        "grouped_moe",
        lambda *args, **kwargs: pytest.fail("W8A8 must use the clamped common path, including DP1/EP1"),
        raising=False,
    )
    monkeypatch.setattr(
        glm5_next.kernels,
        "moe_gate_routing",
        lambda *args, **kwargs: (torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.int32)),
        raising=False,
    )
    monkeypatch.setattr(glm5_next.distributed, "gather_dp_execution_tokens", gather, raising=False)
    monkeypatch.setattr(
        glm5_next.distributed, "moe_tp_all_reduce", lambda output: calls.append("moe_tp"), raising=False
    )
    monkeypatch.setattr(
        glm5_next.distributed, "moe_ep_all_reduce", lambda output: calls.append("moe_ep"), raising=False
    )
    monkeypatch.setattr(glm5_next.distributed, "all_reduce_", lambda output: calls.append("tp"), raising=False)
    from xllm.python.layers import moe_parallel

    monkeypatch.setattr(
        moe_parallel,
        "get_forward_context",
        lambda: SimpleNamespace(metadata=SimpleNamespace(dp_execution_token_counts=(1, 2))),
    )
    output = layer(hidden)
    torch.testing.assert_close(output, torch.ones_like(hidden) * (config.routed_scaling_factor + 3))
    expected = ["gather"] if dp_size > 1 else []
    expected.append("grouped")
    if moe_tp_size > 1:
        expected.append("moe_tp")
    if ep_size > 1:
        expected.append("moe_ep")
    assert calls == expected


@pytest.mark.parametrize("tp_size", [1, 2])
def test_bf16_tp_only_preserves_one_combined_reduction(monkeypatch: pytest.MonkeyPatch, tp_size: int) -> None:
    config = _config(tp_size=tp_size)
    layer = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
    layer.shared_experts = _SharedExperts()
    hidden = torch.randn(1, 3, config.hidden_size)
    calls = []

    class Experts(nn.Module):
        def forward(self, inputs: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            calls.append("bf16")
            return torch.ones_like(inputs) * config.routed_scaling_factor

    def reduce(output: torch.Tensor) -> None:
        torch.testing.assert_close(output, torch.ones_like(hidden) * (config.routed_scaling_factor + 3))
        calls.append("tp")

    layer.experts = Experts()
    monkeypatch.setattr(glm5_next.distributed, "all_reduce_", reduce, raising=False)
    output = layer(hidden)
    torch.testing.assert_close(output, torch.ones_like(hidden) * (config.routed_scaling_factor + 3))
    assert calls == ["bf16"] + (["tp"] if tp_size > 1 else [])


@pytest.mark.parametrize("dp_size,ep_size,moe_tp_size", [(1, 2, 1), (1, 2, 2), (2, 1, 4), (2, 2, 2)])
def test_shared_experts_keep_attention_tp_layout(dp_size: int, ep_size: int, moe_tp_size: int) -> None:
    config = _config(
        tp_size=ep_size * moe_tp_size // dp_size, dp_size=dp_size, ep_size=ep_size, moe_tp_size=moe_tp_size
    )
    layer = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
    assert layer.shared_experts.gate_up_proj.weight.shape == (
        2 * config.moe_intermediate_size // config.tp_size,
        config.hidden_size,
    )


@pytest.mark.parametrize(
    "dp_size,cp_size,tp_size,ep_size",
    [
        (1, 1, 1, 1),
        (1, 1, 8, 1),
        (1, 1, 8, 8),
        (2, 1, 4, 8),
        (2, 1, 4, 4),
        (4, 1, 2, 2),
        (2, 1, 4, 1),
        (1, 2, 4, 1),
        (1, 2, 4, 8),
        (2, 2, 2, 4),
        (2, 2, 2, 8),
    ],
)
@pytest.mark.parametrize("empty_rank", [False, True])
def test_joint_reduction_injects_shared_once_in_its_dp_rows(
    monkeypatch: pytest.MonkeyPatch, dp_size: int, cp_size: int, tp_size: int, ep_size: int, empty_rank: bool
) -> None:
    from xllm.python.layers import moe_parallel

    world_size = dp_size * cp_size * tp_size
    moe_tp_size = world_size // ep_size
    counts = tuple(1 if empty_rank and rank == 0 else rank + 2 for rank in range(dp_size))
    offsets = [sum(counts[:rank]) for rank in range(dp_size)]
    hidden = torch.arange(1, sum(counts) * 8 + 1, dtype=torch.float64).view(-1, 8)
    if empty_rank:
        hidden[:1].zero_()  # Native execution materializes a dummy row.
    combined_partials = []

    class SharedPartial(nn.Module):
        def __init__(self, rank: int, expected: torch.Tensor) -> None:
            super().__init__()
            self.rank = rank
            self.expected = expected

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            torch.testing.assert_close(inputs, self.expected, rtol=0, atol=0)
            return inputs * (self.rank + 1)

    monkeypatch.setattr(
        moe_parallel,
        "get_forward_context",
        lambda: SimpleNamespace(metadata=SimpleNamespace(dp_execution_token_counts=counts)),
    )
    monkeypatch.setattr(
        glm5_next.distributed,
        "all_reduce_",
        lambda output: pytest.fail("shared must not issue a TP reduction"),
        raising=False,
    )
    monkeypatch.setattr(glm5_next, "get_forward_context_or_none", lambda: None)
    for rank in range(world_size):
        dp_rank, local_rank = divmod(rank, cp_size * tp_size)
        cp_rank, tp_rank = divmod(local_rank, tp_size)
        config = _config(
            tp_size=tp_size,
            tp_rank=tp_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
            cp_size=cp_size,
            cp_rank=cp_rank,
            ep_size=ep_size,
            ep_rank=rank // moe_tp_size,
            moe_tp_size=moe_tp_size,
            moe_tp_rank=rank % moe_tp_size,
            n_routed_experts=8,
            moe_intermediate_size=16,
            dtype=torch.float64,
        )
        layer = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
        layer.use_w8a8 = True
        local = hidden.narrow(0, offsets[dp_rank], counts[dp_rank])
        layer.shared_experts = SharedPartial(tp_rank, local)
        for name in ("experts_w13", "experts_w2", "experts_w13_scale", "experts_w2_scale"):
            setattr(layer, name, torch.empty(0))
        monkeypatch.setattr(
            glm5_next.distributed,
            "gather_dp_execution_tokens",
            lambda inputs, execution_counts, index: (hidden.clone(), offsets[index]),
            raising=False,
        )
        monkeypatch.setattr(
            glm5_next.kernels,
            "moe_gate_routing",
            lambda *args, **kwargs: (torch.ones(sum(counts), 2), torch.zeros(sum(counts), 2, dtype=torch.int32)),
            raising=False,
        )
        monkeypatch.setattr(
            glm5_next.kernels,
            "grouped_moe_with_selected_experts",
            lambda inputs, *args, rank=rank, **kwargs: inputs * (rank + 1),
            raising=False,
        )
        captures = []
        monkeypatch.setattr(
            glm5_next.distributed,
            "moe_tp_all_reduce",
            lambda output, captures=captures: captures.append(output.clone()),
            raising=False,
        )
        monkeypatch.setattr(
            glm5_next.distributed,
            "moe_ep_all_reduce",
            lambda output, captures=captures: captures.append(output.clone()),
            raising=False,
        )
        output = layer(local)
        assert output.dtype == local.dtype
        assert len(captures) == int(moe_tp_size > 1) + int(ep_size > 1)
        expected = (hidden * ((rank + 1) * config.routed_scaling_factor)).float()
        if cp_rank == 0:
            expected.narrow(0, offsets[dp_rank], counts[dp_rank]).add_((local * (tp_rank + 1)).float())
        # TP1/EP1 has no collective to capture, but must account for the same
        # routed and shared contributions in its final output.
        partials = captures or [output.float()]
        for captured in partials:
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        combined_partials.append(partials[0])

    # An independent full-world sum checks contribution accounting, including
    # MoE-TP groups that cross attention-DP boundaries. This is a CPU contract
    # test, not evidence that real distributed collectives ran.
    expected_routed = hidden * (world_size * (world_size + 1) / 2 * config.routed_scaling_factor)
    expected_shared = hidden * (tp_size * (tp_size + 1) / 2)
    torch.testing.assert_close(
        torch.stack(combined_partials).double().sum(0), expected_routed + expected_shared, rtol=0, atol=0
    )


class _StateDict:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors
        self.loaded: list[str] = []

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get_tensor(self, name: str) -> torch.Tensor:
        self.loaded.append(name)
        return self.tensors[name]


def test_expert_loader_only_reads_local_experts() -> None:
    config = _config(tp_size=4, tp_rank=3, ep_size=2, ep_rank=1, moe_tp_size=2, moe_tp_rank=1)
    config.dtype = torch.bfloat16
    moe = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
    tensors = {}
    for expert in range(4):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"experts.{expert}.{projection}"
            weight = torch.arange(64).reshape(8, 8) + expert
            tensors[prefix + ".weight"] = weight.to(torch.int8)
            tensors[prefix + ".weight_scale"] = torch.arange(8, dtype=torch.float32).reshape(8, 1) + expert
            tensors[prefix + ".weight_offset"] = torch.zeros(8, 1)
    state_dict = _StateDict(tensors)
    loader = W8A8WeightLoader(moe, [state_dict], tp_size=4, tp_rank=3)
    moe.load_experts_w8a8(loader, "experts.")
    assert not any("experts.0." in name or "experts.1." in name for name in state_dict.loaded)
    gate_up, down = moe.experts_w13, moe.experts_w2
    for local_index, expert in enumerate((2, 3)):
        expected = tensors[f"experts.{expert}.gate_proj.weight"][4:]
        torch.testing.assert_close(gate_up[local_index], torch.cat((expected, expected)))
        expected_down = tensors[f"experts.{expert}.down_proj.weight"][:, 4:]
        torch.testing.assert_close(down[local_index], expected_down)
        scale = tensors[f"experts.{expert}.gate_proj.weight_scale"][4:]
        torch.testing.assert_close(moe.experts_w13_scale[local_index], torch.cat((scale, scale)))
        torch.testing.assert_close(
            moe.experts_w2_scale[local_index],
            tensors[f"experts.{expert}.down_proj.weight_scale"].to(torch.bfloat16),
        )
    assert not torch.count_nonzero(moe.experts_w13_offset)
    assert not torch.count_nonzero(moe.experts_w2_offset)


@pytest.mark.parametrize("packed", [False, True])
def test_bf16_expert_tp_matches_unsharded(packed: bool) -> None:
    config = _config(tp_size=2)
    torch.manual_seed(7)
    moe = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
    full = glm5_next.Glm5NextExperts(_config(), torch.float32, torch.device("cpu"))
    nn.init.normal_(full.gate_up_proj, std=0.1)
    nn.init.normal_(full.down_proj, std=0.1)
    if packed:
        weights = {"experts." + name: weight for name, weight in full.named_parameters()}
    else:
        weights = {}
        for i, (gate_up, down) in enumerate(zip(full.gate_up_proj, full.down_proj)):
            gate, up = gate_up.chunk(2)
            for name, tensor in (("gate", gate), ("up", up), ("down", down)):
                weights[f"experts.{i}.{name}_proj.weight"] = tensor
    hidden = torch.randn(3, config.hidden_size)
    ids = torch.tensor([[0, 1], [2, 3], [1, 3]])
    scores = torch.rand(3, 2)
    output = torch.zeros_like(hidden)
    for rank in range(config.tp_size):
        loader = QLinearWeightLoader(moe, [_StateDict(weights)], config.tp_size, rank)
        moe.load_experts_bf16(loader, "experts.")
        output += moe.experts._forward_graph_friendly(hidden, ids, scores)
    torch.testing.assert_close(output, full._forward_eager(hidden, ids, scores))


@pytest.mark.parametrize("shape", [(1, 8), (4, 8), (1, 4, 8)])
def test_quantized_expert_scales_are_loaded_in_kernel_dtypes(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
) -> None:
    config = glm5_next.Glm5NextConfig(
        hidden_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        tp_size=1,
    )
    module = glm5_next.Glm5NextMoE(config, torch.device("cpu"))
    monkeypatch.setattr(module.shared_experts, "forward", lambda hidden: hidden)
    assert module.gate.weight.dtype == torch.float32
    module.use_w8a8 = True
    original = torch.linspace(0.001, 1.0, 32).view(4, 8, 1)
    gate_up_scale = torch.linspace(0.001, 1.0, 16).view(16, 1)
    tensors: dict[str, torch.Tensor] = {}
    for expert_index in range(config.n_routed_experts):
        expert_tensors = {
            "gate_proj.weight": torch.ones(16, 8, dtype=torch.int8),
            "gate_proj.weight_scale": gate_up_scale,
            "gate_proj.weight_offset": torch.zeros(16, 1),
            "up_proj.weight": torch.ones(16, 8, dtype=torch.int8),
            "up_proj.weight_scale": gate_up_scale,
            "up_proj.weight_offset": torch.zeros(16, 1),
            "down_proj.weight": torch.ones(8, 16, dtype=torch.int8),
            "down_proj.weight_scale": original[expert_index],
            "down_proj.weight_offset": torch.zeros(8, 1),
        }
        tensors.update({f"experts.{expert_index}.{name}": value for name, value in expert_tensors.items()})
    loader = W8A8WeightLoader(module, [_StateDict(tensors)], 1, 0)
    monkeypatch.setattr(glm5_next.kernels, "format_cast_nz", lambda weight: weight, raising=False)

    module.load_experts_w8a8(loader, "experts.")

    torch.testing.assert_close(module.experts_w2_scale, original.bfloat16(), rtol=0, atol=0)
    module.process_weights_after_loading()

    expected_w13_scale = torch.cat((gate_up_scale, gate_up_scale)).view(1, 32).expand(4, 32)
    torch.testing.assert_close(module.experts_w13_scale, expected_w13_scale, rtol=0, atol=0)
    torch.testing.assert_close(module.experts_w2_scale, original.view(4, 8).bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(module.state_dict()["experts_w2_scale"], original.view(4, 8).bfloat16(), rtol=0, atol=0)
    calls: list[object] = []

    def grouped_moe(hidden: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        assert args[4] is module.experts_w13_scale
        calls.append(args[5])
        return torch.zeros_like(hidden)

    monkeypatch.setattr(glm5_next.kernels, "grouped_moe_with_selected_experts", grouped_moe, raising=False)

    def route(
        logits: torch.Tensor, bias: torch.Tensor, *args: object, routed_scaling_factor: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert logits.dtype == torch.float32
        assert bias is module.e_score_correction_bias
        return (
            torch.ones(logits.shape[0], config.num_experts_per_tok),
            torch.zeros(logits.shape[0], config.num_experts_per_tok, dtype=torch.int32),
        )

    monkeypatch.setattr(glm5_next.kernels, "moe_gate_routing", route, raising=False)
    hidden = torch.ones(shape, dtype=torch.bfloat16)
    for _ in range(2):
        torch.testing.assert_close(module(hidden), hidden, rtol=0, atol=0)
    assert len(calls) == 2
    assert all(scale is module.experts_w2_scale for scale in calls)


@pytest.mark.parametrize("quantized", [False, True])
def test_router_loading_preserves_fp32_weights_and_bias_after_model_cast(
    monkeypatch: pytest.MonkeyPatch, quantized: bool
) -> None:
    config = _config(dtype=torch.bfloat16)
    module = glm5_next.Glm5NextMoE(config, torch.device("cpu")).bfloat16()
    model = glm5_next.Glm5NextForCausalLM.__new__(glm5_next.Glm5NextForCausalLM)
    nn.Module.__init__(model)
    model.cfg = config
    model.model = nn.Module()
    layer = nn.Module()
    layer.mlp = module
    model.model.layers = nn.ModuleList([layer])
    prefix = "model.layers.0.mlp."
    weight = torch.linspace(0.001, 0.2, 32).view(4, 8)
    bias = torch.tensor([1.0001, 1.0002, 1.0003, 1.0004])
    tensors = {prefix + "gate.weight": weight, prefix + "gate.e_score_correction_bias": bias}
    if quantized:
        tensors[prefix + "experts.0.gate_proj.weight_scale"] = torch.ones(1)
    loader = QLinearWeightLoader(model, [_StateDict(tensors)], 1, 0)
    monkeypatch.setattr(module, "load_experts_w8a8", lambda *_args: None)
    monkeypatch.setattr(module, "load_experts_bf16", lambda *_args: None)
    monkeypatch.setattr(model, "_load_mlp_fp_or_w8a8", lambda *_args: None)
    monkeypatch.setattr(module, "process_weights_after_loading", lambda: None)
    model._load_mlp(loader, 0)
    assert module.use_w8a8 == quantized
    assert module.gate.weight.dtype == torch.float32
    assert module.e_score_correction_bias.dtype == torch.float32
    torch.testing.assert_close(module.gate.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(module.e_score_correction_bias, bias, rtol=0, atol=0)
    pointers = (module.gate.weight.data_ptr(), module.e_score_correction_bias.data_ptr())
    model._load_mlp(loader, 0)
    assert pointers == (module.gate.weight.data_ptr(), module.e_score_correction_bias.data_ptr())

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

"""DeepSeek-V4 Python model: config parsing, registry, structure.

Pure-Python: does not load compiled operators or weights.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch

from tests.python.model_config_test_utils import split_parallel_config
from xllm.python import kernels
from xllm.python.model_loader import W8A8WeightLoader
from xllm.python.model_loader.sharding import shard_tensor
from xllm.python.models import deepseek_v4, deepseek_v32
from xllm.python.models.deepseek_v4 import (
    DeepseekV4Config,
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
    DeepseekV4MoE,
    DeepseekV4RotaryEmbedding,
)
from xllm.python.models.deepseek_v32 import DeepseekV3MLP, W8A8DynamicLinear, _swiglu_with_clamp

_DSV4_CONFIG = {
    "model_type": "deepseek_v4",
    "hidden_size": 4096,
    "num_hidden_layers": 4,
    "num_attention_heads": 64,
    "head_dim": 512,
    "vocab_size": 129280,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 1048576,
    "original_max_position_embeddings": 65536,
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "type": "yarn",
    },
    "q_lora_rank": 1024,
    "qk_rope_head_dim": 64,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "compress_ratios": [0, 4, 128, 4],
    "sliding_window": 128,
    "index_head_dim": 128,
    "index_n_heads": 64,
    "index_topk": 512,
    "n_activated_experts": 6,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "scoring_func": "sqrtsoftplus",
    "n_routed_experts": 256,
    "moe_intermediate_size": 2048,
    "first_k_dense_replace": 0,
}


def test_config_from_dict_reads_dsv4_fields() -> None:
    cfg = DeepseekV4Config.from_dict(*split_parallel_config(_DSV4_CONFIG))
    assert cfg.model_type == "deepseek_v4"
    assert cfg.n_layers == 4
    assert cfg.compress_ratios == [1, 4, 128, 4]
    assert cfg.sliding_window == 128
    assert cfg.o_lora_rank == 1024
    assert cfg.o_groups == 8
    assert cfg.hc_mult == 4
    assert cfg.index_topk == 512
    assert cfg.rope_scaling_factor == 16.0
    assert cfg.layers_to_capture == ()


def test_config_prefers_dsv4_model_args_over_zero_legacy_rope_fields() -> None:
    cfg = DeepseekV4Config.from_dict(
        *split_parallel_config(
            {
                **_DSV4_CONFIG,
                "rope_scaling": None,
                "factor": 8.0,
                "beta_fast": 24.0,
                "beta_slow": 2.0,
                "rope_scaling_factor": 0.0,
                "rope_scaling_beta_fast": 0.0,
                "rope_scaling_beta_slow": 0.0,
            }
        )
    )

    assert cfg.rope_scaling_factor == 8.0
    assert cfg.rope_beta_fast == 24
    assert cfg.rope_beta_slow == 2


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"num_hash_layers": 2}, 2),
        ({"n_hash_layers": 0}, 0),
        ({"n_hash_layers": 1, "num_hash_layers": 2}, 1),
    ],
)
def test_config_accepts_native_and_legacy_hash_layer_fields(fields: dict, expected: int) -> None:
    cfg = DeepseekV4Config.from_dict(*split_parallel_config({**_DSV4_CONFIG, **fields}))
    assert cfg.n_hash_layers == expected


def test_rotary_cache_matches_cpp_cpu_float32_construction() -> None:
    rotary = DeepseekV4RotaryEmbedding(
        rotary_dim=64,
        max_position_embeddings=87,
        scaling_factor=16.0,
        theta=10000.0,
        beta_fast=32,
        beta_slow=1,
        old_context_len=1048576,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )

    # Position 86, frequency 1 is the first observed CPU/NPU rounding split.
    # Lock the Python cache to the value produced by the C++ CPU path.
    assert rotary.cos_sin_cache[86, 1].item() == -0.087890625


def test_rotary_cache_shares_identical_descriptors() -> None:
    args = dict(
        rotary_dim=64,
        max_position_embeddings=87,
        scaling_factor=16.0,
        theta=160000.0,
        beta_fast=32,
        beta_slow=1,
        old_context_len=1048576,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    c4 = DeepseekV4RotaryEmbedding(**args)
    c128 = DeepseekV4RotaryEmbedding(**args)
    default = DeepseekV4RotaryEmbedding(**{**args, "theta": 10000.0})

    assert c4.cos_sin_cache.data_ptr() == c128.cos_sin_cache.data_ptr()
    assert c4.cos_sin_cache.data_ptr() != default.cos_sin_cache.data_ptr()


def test_attention_builds_compression_modules_only_for_matching_ratios() -> None:
    cfg = DeepseekV4Config.from_dict(*split_parallel_config({**_DSV4_CONFIG, "dtype": torch.float32}))
    c1 = DeepseekV4DecoderLayer(cfg, layer_id=0, device=torch.device("cpu")).self_attn
    c4 = DeepseekV4DecoderLayer(cfg, layer_id=1, device=torch.device("cpu")).self_attn
    c128 = DeepseekV4DecoderLayer(cfg, layer_id=2, device=torch.device("cpu")).self_attn

    assert c1.indexer is None
    assert not hasattr(c1, "cmp_wkv")
    assert c4.indexer is not None
    assert hasattr(c4, "cmp_wkv")
    assert c128.indexer is None
    assert hasattr(c128, "cmp_wkv")


def test_compressor_weights_are_cached_as_non_persistent_bf16(monkeypatch) -> None:
    cfg = DeepseekV4Config.from_dict(*split_parallel_config({**_DSV4_CONFIG, "dtype": torch.float32}))
    attention = DeepseekV4DecoderLayer(cfg, layer_id=1, device=torch.device("cpu")).self_attn
    for projection in (attention.q_a_proj, attention.kv_proj, attention.q_b_proj, attention.indexer.wq_b):
        projection.weight_offset.zero_()
    monkeypatch.setattr(deepseek_v32.kernels, "prepare_quant_weight", lambda weight: weight, raising=False)

    attention.process_weights_after_loading()

    assert attention._cmp_wkv_bf16.dtype == torch.bfloat16
    assert attention._cmp_wgate_bf16.dtype == torch.bfloat16
    assert attention._cmp_norm_bf16.dtype == torch.bfloat16
    assert attention.indexer._compressor_wkv_bf16.dtype == torch.bfloat16
    assert attention.indexer._compressor_wgate_bf16.dtype == torch.bfloat16
    assert attention.indexer._compressor_norm_bf16.dtype == torch.bfloat16
    assert not any(name.endswith("_bf16") for name in attention.state_dict())


def test_moe_gate_state_matches_cpp_parameter_ownership() -> None:
    cfg = DeepseekV4Config.from_dict(
        *split_parallel_config({**_DSV4_CONFIG, "n_hash_layers": 3, "dtype": torch.float32})
    )

    hash_moe = DeepseekV4MoE(cfg, layer_id=2, device=torch.device("cpu"))
    non_hash_moe = DeepseekV4MoE(cfg, layer_id=3, device=torch.device("cpu"))

    hash_params = dict(hash_moe.named_parameters())
    non_hash_params = dict(non_hash_moe.named_parameters())
    assert "tid2eid" in hash_params
    assert not hash_params["tid2eid"].requires_grad
    assert "e_score_correction_bias" in non_hash_params
    assert not non_hash_params["e_score_correction_bias"].requires_grad


def test_clamped_swiglu_matches_cpp_activation_formula() -> None:
    x = torch.tensor([[-20.0, 5.0, 20.0, 12.0, -15.0, 3.0]], dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate.float().clamp_max(10.0)) * up.float().clamp(min=-10.0, max=10.0)).to(
        x.dtype
    )

    torch.testing.assert_close(_swiglu_with_clamp(x, 10.0), expected)


def test_dynamic_linear_preserves_v3_and_v4_weight_layout_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []

    def fake_quant_matmul(x, weight, transpose2, scale, offset, pertoken, bias, output_dtype):
        calls.append(transpose2)
        return torch.empty((x.size(0), scale.numel()), dtype=output_dtype)

    monkeypatch.setattr(deepseek_v32.kernels, "quant_matmul", fake_quant_matmul, raising=False)
    monkeypatch.setattr(
        deepseek_v32.kernels,
        "prepare_quant_weight",
        lambda weight: weight.transpose(0, 1).contiguous(),
        raising=False,
    )
    x = torch.ones((2, 3), dtype=torch.int8)
    pertoken = torch.ones((2,), dtype=torch.float32)

    v3 = W8A8DynamicLinear(3, 4, torch.device("cpu"))
    v3.weight_offset.zero_()
    v3.process_weights_after_loading()
    assert v3.weight.shape == (3, 4)
    v3.forward_quantized(x, pertoken)

    v4 = W8A8DynamicLinear(3, 4, torch.device("cpu"), transpose_weight_after_loading=False)
    v4.weight_offset.zero_()
    v4.process_weights_after_loading()
    assert v4.weight.shape == (4, 3)
    v4.forward_quantized(x, pertoken)

    assert calls == [False, True]


def test_dequant_swiglu_quant_can_write_into_caller_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = DeepseekV4Config.from_dict(*split_parallel_config(_DSV4_CONFIG))
    mlp = DeepseekV3MLP(cfg, torch.device("cpu"))
    gate_up = torch.ones((1, 2 * mlp.down_proj.in_features), dtype=torch.int8)
    act_int8 = torch.ones((1, mlp.down_proj.in_features), dtype=torch.int8)
    output = torch.empty((1, cfg.hidden_size), dtype=torch.bfloat16)
    calls: list[torch.Tensor] = []

    monkeypatch.setattr(
        deepseek_v32.kernels,
        "dynamic_quant",
        lambda _x: (torch.ones((1, cfg.hidden_size), dtype=torch.int8), torch.ones(1)),
        raising=False,
    )
    monkeypatch.setattr(mlp.gate_up_proj, "forward_accumulated", lambda _x: gate_up)
    monkeypatch.setattr(
        deepseek_v32.kernels,
        "dequant_swiglu_quant",
        lambda *_args: (act_int8, torch.ones(1)),
        raising=False,
    )

    def fake_quant_matmul_out(*_args: object, out: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        calls.append(out)
        return out

    monkeypatch.setattr(deepseek_v32.kernels, "quant_matmul_out", fake_quant_matmul_out, raising=False)
    result = mlp.forward_dequant_swiglu_quant(torch.ones((1, cfg.hidden_size)), output=output)

    assert result is output
    assert calls == [output]


def test_dense_mlp_uses_native_aware_tp_reduce(monkeypatch) -> None:
    cfg = DeepseekV4Config.from_dict(*split_parallel_config({**_DSV4_CONFIG, "tp_size": 2}))
    mlp = DeepseekV3MLP(cfg, torch.device("cpu"))
    mlp.gate_up_proj.forward = MagicMock(return_value=torch.ones(1, 2 * mlp.gate_up_proj.out_features))
    mlp.down_proj.forward = MagicMock(return_value=torch.ones(1, cfg.hidden_size))
    monkeypatch.setattr(
        deepseek_v32,
        "_swiglu_with_clamp",
        lambda tensor, limit: tensor[..., : tensor.shape[-1] // 2],
    )
    tp_reduce = MagicMock()
    monkeypatch.setattr(deepseek_v32.distributed, "tp_all_reduce", tp_reduce, raising=False)

    mlp(torch.ones(1, cfg.hidden_size))

    tp_reduce.assert_called_once()


def _capture_test_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    layers_to_capture: tuple[int, ...],
    capture_pre_hc_head: bool = False,
    cp_size: int = 1,
    cp_rank: int = 0,
) -> tuple[DeepseekV4Model, SimpleNamespace]:
    class Embedding(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            values = input_ids.to(torch.float32)
            return torch.stack((values, values + 10.0), dim=-1)

    class Layer(torch.nn.Module):
        def forward(
            self,
            hidden: torch.Tensor,
            input_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return hidden + 1.0

    class Norm(torch.nn.Module):
        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden + 5.0

    backend = SimpleNamespace(
        reset_forward=MagicMock(),
        prepare_dsa_metadata_for_forward=MagicMock(),
        localize_dsa_metadata_for_cp=MagicMock(),
    )
    metadata = SimpleNamespace(
        dsa_graph_mode=False,
        dsa_metadata=SimpleNamespace(input_rope_by_ratio={}),
        is_dummy=True,
        is_prefill=False,
        is_chunked_prefill=False,
        q_seq_lens_host=None,
        kv_seq_lens_host=torch.empty(0, dtype=torch.int32),
    )
    monkeypatch.setattr(
        deepseek_v4,
        "get_forward_context",
        lambda: SimpleNamespace(attention_backend=backend, metadata=metadata),
    )
    model = DeepseekV4Model.__new__(DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.cfg = SimpleNamespace(
        cp_size=cp_size,
        cp_rank=cp_rank,
        hc_mult=2,
        rms_norm_eps=1e-6,
        hc_eps=0.0,
        compress_ratios=(1,),
        layers_to_capture=layers_to_capture,
    )
    model.capture_pre_hc_head = capture_pre_hc_head
    model.embed_tokens = Embedding()
    model.layers = torch.nn.ModuleList([Layer()])
    model.norm = Norm()
    model.rotary = SimpleNamespace(cos_sin_cache=torch.empty(0))
    model.compress_rotary = model.rotary
    model.aux_hidden_capture = deepseek_v4.AuxHiddenCapture(
        layers_to_capture,
        transform=lambda hidden: hidden.mean(dim=1),
    )
    model.hc_head_fn = torch.nn.Parameter(torch.zeros((2, 4)))
    model.hc_head_base = torch.nn.Parameter(torch.zeros(2))
    model.hc_head_scale = torch.nn.Parameter(torch.ones(1))
    return model, metadata


@pytest.mark.parametrize("capture_pre_hc_head", [False, True])
def test_model_returns_pre_hc_hidden_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    capture_pre_hc_head: bool,
) -> None:
    model, _ = _capture_test_model(
        monkeypatch,
        layers_to_capture=(),
        capture_pre_hc_head=capture_pre_hc_head,
    )
    input_ids = torch.tensor([1, 2])
    embedded = model.embed_tokens(input_ids)

    output = model(input_ids, torch.tensor([0, 1]))

    expected_streams = embedded.unsqueeze(1).expand(-1, 2, -1) + 1.0
    expected_hidden = expected_streams.mean(dim=1) + 5.0
    if not capture_pre_hc_head:
        assert isinstance(output, torch.Tensor)
        torch.testing.assert_close(output, expected_hidden)
    else:
        assert isinstance(output, tuple)
        hidden, target_hidden = output
        torch.testing.assert_close(hidden, expected_hidden)
        torch.testing.assert_close(target_hidden, expected_streams.flatten(1))


def test_layer_capture_takes_precedence_over_mtp_target_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _ = _capture_test_model(
        monkeypatch,
        layers_to_capture=(0,),
        capture_pre_hc_head=True,
    )
    input_ids = torch.tensor([1, 2])
    embedded = model.embed_tokens(input_ids)

    output = model(input_ids, torch.tensor([0, 1]))

    assert isinstance(output, tuple)
    hidden, aux_hidden = output
    expected_streams = embedded.unsqueeze(1).expand(-1, 2, -1) + 1.0
    torch.testing.assert_close(aux_hidden, expected_streams.mean(dim=1))
    torch.testing.assert_close(hidden, expected_streams.mean(dim=1) + 5.0)


@pytest.mark.parametrize(
    ("token_count", "cp_rank", "cp_enabled"),
    [(4, 0, True), (5, 1, True), (1, 1, False)],
)
def test_layer_capture_restores_global_rows_with_context_parallelism(
    monkeypatch: pytest.MonkeyPatch,
    token_count: int,
    cp_rank: int,
    cp_enabled: bool,
) -> None:
    model, metadata = _capture_test_model(
        monkeypatch,
        layers_to_capture=(0,),
        cp_size=2,
        cp_rank=cp_rank,
    )
    input_ids = torch.arange(1, token_count + 1)
    positions = torch.arange(token_count)
    metadata.is_dummy = False
    metadata.is_prefill = True
    metadata.q_seq_lens_host = torch.tensor([token_count])
    metadata.kv_seq_lens_host = torch.tensor([token_count])
    for rotary in (model.rotary, model.compress_rotary):
        rotary.cos_sin_cache = torch.zeros((token_count, 2))

    embedded = model.embed_tokens(input_ids)
    expected_streams = embedded.unsqueeze(1).expand(-1, 2, -1) + 1.0
    expected_aux = expected_streams.mean(dim=1)
    gathered = iter((expected_streams, expected_aux))
    collective_inputs: list[torch.Tensor] = []

    class _FakeDistributed:
        @staticmethod
        def all_gather_variable(
            tensor: torch.Tensor,
            token_counts: list[int],
            rank: int,
            group_name: str,
        ) -> torch.Tensor:
            del token_counts, rank, group_name
            collective_inputs.append(tensor)
            return next(gathered)

    from xllm.python.model_executor import v4_cp_context

    monkeypatch.setattr(v4_cp_context, "distributed", _FakeDistributed())

    output = model(input_ids, positions)

    assert isinstance(output, tuple)
    hidden, aux_hidden = output
    torch.testing.assert_close(hidden, expected_aux + 5.0)
    torch.testing.assert_close(aux_hidden, expected_aux)
    assert len(collective_inputs) == (2 if cp_enabled else 0)
    if cp_enabled:
        assert collective_inputs[0].shape[0] == collective_inputs[1].shape[0]


@pytest.mark.parametrize(
    ("checkpoint_prefix", "checkpoint_names"),
    [
        ("layers.0.ffn.", ("gate_proj", "up_proj", "down_proj")),
        ("layers.0.ffn.", ("w1", "w3", "w2")),
        ("layers.0.mlp.", ("gate_proj", "up_proj", "down_proj")),
    ],
)
def test_dense_mlp_loader_maps_dsv4_weight_names(
    checkpoint_prefix: str,
    checkpoint_names: tuple[str, str, str],
) -> None:
    checkpoint_gate, checkpoint_up, checkpoint_down = checkpoint_names
    tensors = {
        f"{checkpoint_prefix}{checkpoint_gate}.weight": torch.arange(12, dtype=torch.int8).reshape(4, 3),
        f"{checkpoint_prefix}{checkpoint_up}.weight": torch.arange(12, 24, dtype=torch.int8).reshape(4, 3),
        f"{checkpoint_prefix}{checkpoint_down}.weight": torch.arange(12, dtype=torch.int8).reshape(3, 4),
        f"{checkpoint_prefix}{checkpoint_gate}.weight_scale": torch.arange(4, dtype=torch.float32).reshape(4, 1),
        f"{checkpoint_prefix}{checkpoint_up}.weight_scale": torch.arange(4, 8, dtype=torch.float32).reshape(4, 1),
        f"{checkpoint_prefix}{checkpoint_down}.weight_scale": torch.arange(3, dtype=torch.float32).reshape(3, 1),
        f"{checkpoint_prefix}{checkpoint_gate}.weight_offset": torch.zeros(4, 1),
        f"{checkpoint_prefix}{checkpoint_up}.weight_offset": torch.zeros(4, 1),
        f"{checkpoint_prefix}{checkpoint_down}.weight_offset": torch.zeros(3, 1),
    }

    class FakeLoader(W8A8WeightLoader):
        def __init__(self) -> None:
            self.tp_size, self.tp_rank = 2, 1
            self.loaded: dict[str, torch.Tensor] = {}

        def has(self, name: str) -> bool:
            return name in tensors

        def get_tensor(self, name: str) -> torch.Tensor:
            return tensors[name]

        def copy_in(self, name: str, tensor: torch.Tensor) -> None:
            self.loaded[name] = tensor

    loader = FakeLoader()
    DeepseekV4ForCausalLM._load_dsv4_dense_mlp(loader, "layers.0.", 0)

    torch.testing.assert_close(
        loader.loaded["model.layers.0.mlp.gate_up_proj.weight"],
        torch.cat(
            [
                tensors[f"{checkpoint_prefix}{checkpoint_gate}.weight"][2:],
                tensors[f"{checkpoint_prefix}{checkpoint_up}.weight"][2:],
            ]
        ),
    )
    torch.testing.assert_close(
        loader.loaded["model.layers.0.mlp.down_proj.weight"],
        tensors[f"{checkpoint_prefix}{checkpoint_down}.weight"][:, 2:],
    )
    torch.testing.assert_close(
        loader.loaded["model.layers.0.mlp.down_proj.weight_scale"],
        tensors[f"{checkpoint_prefix}{checkpoint_down}.weight_scale"],
    )


@pytest.mark.parametrize("quantization", ("w8a8", "w4a8"))
@pytest.mark.parametrize("moe_tp_size", (1, 2))
def test_moe_loader_prepares_down_scales_for_each_quantization(
    monkeypatch: pytest.MonkeyPatch,
    quantization: str,
    moe_tp_size: int,
) -> None:
    cfg = DeepseekV4Config.from_dict(
        *split_parallel_config(
            {
                **_DSV4_CONFIG,
                "hidden_size": 8,
                "moe_intermediate_size": 8,
                "n_routed_experts": 4,
                "n_activated_experts": 2,
                "n_hash_layers": 0,
                "ep_size": 2,
                "ep_rank": 1,
                "moe_tp_size": moe_tp_size,
                "moe_tp_rank": moe_tp_size - 1,
            }
        )
    )
    cfg.dtype = torch.bfloat16
    moe = DeepseekV4MoE(cfg, layer_id=0, device=torch.device("cpu"))
    assert moe.experts_w2_scale.dtype == torch.bfloat16
    assert moe.experts_w13_scale.dtype == torch.float32
    packed_divisor = 2 if quantization == "w4a8" else 1
    tensors = {
        "layers.0.ffn.gate.weight": torch.zeros_like(moe.gate.weight),
        "layers.0.ffn.gate.bias": torch.zeros_like(moe.e_score_correction_bias),
    }
    for expert_id in range(4):
        prefix = f"layers.0.ffn.experts.{expert_id}."
        for projection in ("w1", "w3", "w2"):
            tensors[prefix + projection + ".weight"] = torch.zeros(8 // packed_divisor, 8, dtype=torch.int8)
            tensors[prefix + projection + ".weight_scale"] = (
                torch.linspace(0.1234, 0.5678, 8, dtype=torch.float32).reshape(8, 1) + expert_id
            )
            if quantization == "w4a8":
                bias_groups = 8 if projection == "w2" else 1
                tensors[prefix + projection + ".scale_bias"] = torch.zeros(8, bias_groups)

    def _copy_in(name: str, value: torch.Tensor) -> None:
        moe.get_parameter(name.removeprefix("model.layers.0.mlp.")).data.copy_(value)

    loader = SimpleNamespace(
        has=tensors.__contains__,
        get_tensor=tensors.__getitem__,
        copy_in=_copy_in,
        shard=lambda value, dim, world, rank, contiguous=True: shard_tensor(
            value, dim, rank, world, contiguous=contiguous
        ),
    )
    monkeypatch.setattr(moe.shared_experts.gate_up_proj, "process_weights_after_loading", MagicMock())
    monkeypatch.setattr(moe.shared_experts.down_proj, "process_weights_after_loading", MagicMock())
    monkeypatch.setattr(deepseek_v4, "pack_fractal_nz", lambda value: value)

    DeepseekV4ForCausalLM._load_dsv4_moe(moe, cast("W8A8WeightLoader", loader), "layers.0.", 0)

    assert moe.experts_w2_scale.dtype == (torch.float32 if quantization == "w4a8" else torch.bfloat16)
    moe.process_weights_after_loading()

    expected_scale = torch.stack(
        [tensors[f"layers.0.ffn.experts.{expert_id}.w2.weight_scale"] for expert_id in range(2, 4)]
    )
    assert moe.w4a8_dynamic == (quantization == "w4a8")
    if quantization == "w4a8":
        assert moe.experts_w13_scale.dtype == torch.int64
        expected_scale = expected_scale.transpose(1, 2).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    else:
        assert moe.experts_w13_scale.dtype == torch.float32
        assert moe.experts_w2_offset.dtype == torch.float32
        expected_scale = expected_scale.squeeze(-1).to(torch.bfloat16)
    torch.testing.assert_close(moe.experts_w2_scale, expected_scale, rtol=0, atol=0)


def test_moe_uses_dedicated_group_sizes() -> None:
    cfg_dict = dict(_DSV4_CONFIG)
    cfg_dict.update(
        tp_size=4,
        tp_rank=1,
        ep_size=8,
        ep_rank=3,
        moe_tp_size=1,
        moe_tp_rank=0,
        cp_size=1,
        cp_rank=0,
        dtype=torch.float32,
    )
    cfg = DeepseekV4Config.from_dict(*split_parallel_config(cfg_dict))
    moe = DeepseekV4MoE(cfg, layer_id=0, device=torch.device("cpu"))

    assert moe.moe_tp_size == 1
    assert moe.moe_tp_rank == 0
    assert moe.start_expert_id == 3 * (cfg.n_routed_experts // cfg.ep_size)


@pytest.mark.parametrize(
    ("ep_size", "moe_tp_size", "expected_calls", "expected_output"),
    [
        (2, 2, ["moe_tp", "moe_ep", "moe_tp"], 126),
        (2, 1, ["moe_ep"], 103),
        (1, 2, ["moe_tp"], 16),
    ],
)
def test_moe_reduction_collective_order(
    monkeypatch: pytest.MonkeyPatch,
    ep_size: int,
    moe_tp_size: int,
    expected_calls: list[str],
    expected_output: int,
) -> None:
    calls: list[str] = []

    def moe_tp_all_reduce(tensor: torch.Tensor) -> None:
        calls.append("moe_tp")
        tensor.mul_(2).add_(10)

    def moe_ep_all_reduce(tensor: torch.Tensor) -> None:
        calls.append("moe_ep")
        tensor.add_(100)

    monkeypatch.setattr(
        deepseek_v4,
        "distributed",
        SimpleNamespace(moe_tp_all_reduce=moe_tp_all_reduce, moe_ep_all_reduce=moe_ep_all_reduce),
    )
    moe = DeepseekV4MoE(
        DeepseekV4Config(
            hidden_size=4,
            moe_intermediate_size=4,
            n_routed_experts=2,
            n_activated_experts=1,
            n_hash_layers=0,
            ep_size=ep_size,
            moe_tp_size=moe_tp_size,
            dtype=torch.float32,
        ),
        layer_id=0,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(
        deepseek_v4, "moe_gating_top_k_hash", lambda **_: (torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32), None)
    )
    monkeypatch.setattr(kernels, "grouped_moe_with_selected_experts", lambda hidden, *_: torch.ones_like(hidden))
    monkeypatch.setattr(moe.shared_experts, "forward", lambda hidden: torch.full_like(hidden, 2.0))
    output = moe(torch.zeros(1, 4))

    assert calls == expected_calls
    torch.testing.assert_close(output, torch.full_like(output, expected_output))


def test_v4_o_b_row_parallel_keeps_checkpoint_layout() -> None:
    """Native o_b consumes [N, K] through F.linear for BF16 parity."""
    cfg = DeepseekV4Config.from_dict(*split_parallel_config({**_DSV4_CONFIG, "dtype": torch.float32}))
    layer = DeepseekV4DecoderLayer(cfg, layer_id=0, device=torch.device("cpu"))

    assert layer.self_attn.o_b_proj._use_checkpoint_layout is True
    layer.self_attn.o_b_proj.process_weights_after_loading()
    assert layer.self_attn.o_b_proj._weight_is_transposed is False

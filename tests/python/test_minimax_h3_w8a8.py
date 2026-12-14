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

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from tools.quantize_minimax_h3 import export_minimax_h3
from xllm.python.dit.parallel import ParallelLinear, TensorParallel, W8A8ParallelLinear, load_component_weights
from xllm.python.dit.pipelines.minimax_h3 import MiniMaxH3Pipeline


class _TensorShard:
    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        self._weights = weights

    def keys(self) -> list[str]:
        return list(self._weights)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._weights[name]


def _bf16_dtype(_name: str) -> torch.dtype:
    return torch.bfloat16


@pytest.mark.parametrize("row", [False, True], ids=["packed-column", "row"])
@pytest.mark.parametrize("w8a8", [False, True], ids=["bf16", "w8a8"])
def test_online_dit_projection_loads_tp_shard_and_preserves_bias(row: bool, w8a8: bool) -> None:
    if w8a8 and (not hasattr(torch, "npu") or not torch.npu.is_available()):
        pytest.skip("requires an available Ascend NPU")
    device = torch.device("npu", torch.npu.current_device()) if w8a8 else torch.device("cpu")
    generator = torch.Generator().manual_seed(73)
    weight = (0.25 * torch.randn(256, 256, generator=generator)).bfloat16()
    bias = torch.linspace(-2, 1, 256, dtype=torch.bfloat16)
    hidden = torch.randn(2, 9, 128 if row else 256, generator=generator).bfloat16()
    hidden[0, 0].zero_()

    def reduce(tensor: torch.Tensor) -> torch.Tensor:
        # Simulate an identical peer partial and expose bias added before reduce.
        return 2 * tensor

    def gather(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    tp = TensorParallel(rank=1, size=2, reduce=reduce, gather=gather)
    linear = W8A8ParallelLinear if w8a8 else ParallelLinear
    model = nn.Sequential(linear(nn.Linear(256, 256, device="meta"), tp, row=row, packed=not row))
    shard = _TensorShard({"0.weight": weight, "0.bias": bias})
    load_component_weights(model, [shard], device, _bf16_dtype)

    if row:
        expected = 2 * F.linear(hidden, weight[:, 128:]) + bias
    else:
        channel_indices = torch.cat((torch.arange(64, 128), torch.arange(192, 256)))
        expected = F.linear(hidden, weight[channel_indices], bias[channel_indices])

    actual = model(hidden.to(device)).cpu()
    assert model[0].weight.dtype == (torch.int8 if w8a8 else torch.bfloat16)
    if w8a8:
        assert model[0].weight_scale.shape == (expected.size(-1),)
        assert model[0].weight_scale.dtype == torch.float32
        assert "0.weight_scale" not in model.state_dict()
        torch.testing.assert_close(actual[0, 0], expected[0, 0], rtol=0, atol=0)
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error.item() < 0.02
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_online_dit_projection_rejects_serialized_int8_weight() -> None:
    identity = nn.Identity()
    tp = TensorParallel(rank=0, size=1, reduce=identity, gather=identity)
    model = nn.Sequential(W8A8ParallelLinear(nn.Linear(64, 64, bias=False, device="meta"), tp))
    shard = _TensorShard({"0.weight": torch.zeros(64, 64, dtype=torch.int8)})
    with pytest.raises(ValueError, match="0.weight must be a dense floating point tensor"):
        load_component_weights(model, [shard], torch.device("cpu"), _bf16_dtype)


def _make_serialized_projection(
    tp_size: int, layout: str, *, requires_weight_offset: bool = False
) -> tuple[nn.Sequential, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    identity = nn.Identity()
    row = layout == "row"
    packed = layout == "packed-column"

    def reduce(value: torch.Tensor) -> torch.Tensor:
        return 2 * value if row else value

    group = TensorParallel(rank=tp_size - 1, size=tp_size, reduce=reduce, gather=identity)
    model = nn.Sequential(
        W8A8ParallelLinear(
            nn.Linear(256, 256, device="meta"),
            group,
            row=row,
            packed=packed,
            serialized=True,
            requires_weight_offset=requires_weight_offset,
        )
    )
    generator = torch.Generator().manual_seed(73)
    weight = torch.randint(-64, 65, (256, 256), generator=generator, dtype=torch.int8)
    scale = torch.linspace(0.001, 0.008, 256)
    bias = torch.linspace(-2, 1, 256, dtype=torch.bfloat16)
    ranks = torch.arange(256).reshape(tp_size, -1)
    output_channels = ranks[-1]
    if row:
        output_channels = torch.arange(256)
    elif packed:
        output_channels = torch.arange(256).view(2, tp_size, -1)[:, -1].flatten()
    input_channels = ranks[-1] if row else torch.arange(256)
    return model, weight, scale, bias, output_channels, input_channels


@pytest.mark.parametrize("layout", ["column", "packed-column", "row"])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_serialized_dit_projection_loads_weight_and_scale_shards(tmp_path: Path, layout: str, tp_size: int) -> None:
    model, weight, scale, bias, outputs, inputs = _make_serialized_projection(
        tp_size, layout, requires_weight_offset=True
    )
    weight_path = tmp_path / "weight.safetensors"
    scale_path = tmp_path / "scale.safetensors"
    save_file({"0.weight": weight, "0.bias": bias}, weight_path)
    save_file({"0.weight_scale": scale[:, None], "0.weight_offset": torch.zeros_like(scale)}, scale_path)
    with safe_open(scale_path, framework="pt") as scales, safe_open(weight_path, framework="pt") as weights:
        load_component_weights(model, [scales, weights], torch.device("cpu"), _bf16_dtype)

    torch.testing.assert_close(model[0].weight.T, weight[outputs][:, inputs], rtol=0, atol=0)
    torch.testing.assert_close(model[0].weight_scale, scale[outputs], rtol=0, atol=0)
    torch.testing.assert_close(model[0].bias, bias[outputs], rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["packed-column", "row"])
def test_serialized_dit_projection_matches_dequantized_reference(layout: str) -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an available Ascend NPU")
    device = torch.device("npu", torch.npu.current_device())
    model, weight, scale, bias, outputs, inputs = _make_serialized_projection(2, layout)
    shard = _TensorShard({"0.weight": weight, "0.weight_scale": scale, "0.bias": bias})
    load_component_weights(model, [shard], device, _bf16_dtype)
    hidden = torch.randn(2, 9, inputs.numel(), generator=torch.Generator().manual_seed(86)).bfloat16()
    hidden[0, 0].zero_()
    dequantized = (weight[outputs][:, inputs].float() * scale[outputs, None]).bfloat16()
    expected = F.linear(hidden, dequantized)
    if layout == "row":
        expected = 2 * expected
    expected = expected + bias[outputs]
    actual = model(hidden.to(device)).cpu()

    torch.testing.assert_close(model[0].weight_scale.cpu(), scale[outputs], rtol=0, atol=0)
    torch.testing.assert_close(actual[0, 0], expected[0, 0], rtol=0, atol=0)
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error.item() < 0.02


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("weight_scale", None, "Missing DiT weights.*0.weight_scale"),
        ("weight_scale", torch.ones(128), "0.weight_scale must have shape"),
        ("weight_scale", torch.ones(256, dtype=torch.bfloat16), "finite, positive FP32"),
        ("weight_scale", torch.full((256,), float("nan")), "finite, positive FP32"),
        ("weight_offset", torch.ones(256), "must be zero for symmetric W8A8"),
    ],
)
def test_serialized_dit_projection_rejects_invalid_quantization_tensors(
    field: str, value: torch.Tensor | None, error: str
) -> None:
    model, weight, scale, bias, _, _ = _make_serialized_projection(2, "row")
    tensors = {"0.weight": weight, "0.weight_scale": scale, "0.bias": bias}
    if value is None:
        del tensors[f"0.{field}"]
    else:
        tensors[f"0.{field}"] = value
    with pytest.raises(ValueError, match=error):
        load_component_weights(model, [_TensorShard(tensors)], torch.device("cpu"), _bf16_dtype)


@pytest.mark.parametrize("indexed", [False, True])
def test_export_minimax_h3_checkpoint_preserves_layout_and_serializes_scales(tmp_path: Path, indexed: bool) -> None:
    source = tmp_path / "source"
    transformer = source / "transformer"
    transformer.mkdir(parents=True)
    (source / "vae").mkdir()
    (source / "model_index.json").write_text(json.dumps({"transformer": ["diffusers", "MiniMaxH3Transformer3DModel"]}))
    (transformer / "config.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3Transformer3DModel", "num_layers": 1})
    )
    weight_names = [f"transformer_blocks.0.attn.{name}.weight" for name in ("to_q", "to_k", "to_v", "to_out.0")]
    weight_names.extend(["transformer_blocks.0.ff.net.0.proj.weight", "transformer_blocks.0.ff.net.2.weight"])
    original = torch.tensor([[0, 0], [1, -0.5]], dtype=torch.bfloat16)
    unchanged = "transformer_blocks.0.adaln_proj.linear.weight"
    index_name = "diffusion_pytorch_model.safetensors.index.json"
    weight_map = {}
    for index, names in enumerate((weight_names[:3], [*weight_names[3:], unchanged])):
        filename = f"shard-{index}.safetensors"
        tensors = {name: original.clone() for name in names}
        if indexed:
            tensors["unindexed.weight"] = original.clone()
        save_file(tensors, transformer / filename)
        weight_map.update(dict.fromkeys(names, filename))
    if indexed:
        (transformer / index_name).write_text(json.dumps({"weight_map": weight_map}))
        save_file({weight_names[0]: torch.ones_like(original)}, transformer / "unused-variant.safetensors")

    output = tmp_path / "offline"
    export_minimax_h3(source, output, ["transformer"])

    assert (output / "vae").resolve() == source / "vae"
    component = output / "transformer"
    index = json.loads((component / index_name).read_text())["weight_map"]
    description = json.loads((component / "quant_model_description.json").read_text())
    assert set(description) == set(weight_names) | {f"{name}_scale" for name in weight_names}
    assert set(description.values()) == {"W8A8_DYNAMIC"}
    assert set(index) == set(description) | {unchanged}
    assert not (component / "unused-variant.safetensors").exists()
    for name in weight_names:
        assert index[f"{name}_scale"] == index[name]
        with safe_open(component / index[name], framework="pt") as reader:
            weight = reader.get_tensor(name)
            scale = reader.get_tensor(f"{name}_scale")
            assert weight.dtype == torch.int8 and scale.dtype == torch.float32
            assert scale.shape == (2,) and scale[0] > 0
            torch.testing.assert_close(weight.float() * scale[:, None], original.float(), rtol=0, atol=1 / 127)
    with safe_open(component / index[unchanged], framework="pt") as reader:
        torch.testing.assert_close(reader.get_tensor(unchanged), original)


def _new_pipeline(
    device: str, task_type: str, quantization: dict[str, tuple[str, dict[str, str]]], *, online: bool = False
) -> MiniMaxH3Pipeline:
    identity = nn.Identity()

    def exchange(value: torch.Tensor, _scatter_heads: bool) -> torch.Tensor:
        return value

    return MiniMaxH3Pipeline(
        device=device,
        is_driver=True,
        tp_rank=0,
        tp_size=1,
        sp_rank=0,
        sp_size=1,
        vae_rank=0,
        vae_size=1,
        tp_reduce=identity,
        tp_gather=identity,
        sp_gather=identity,
        sp_exchange=exchange,
        vae_gather=identity,
        task_type=task_type,
        prepare_keyframe_image=identity,
        prepare_reference_media=identity,
        prepare_reference_audio=identity,
        w8a8_enabled=online,
        component_quantization=quantization,
    )


@pytest.mark.parametrize(
    ("task_type", "component", "other"),
    [
        ("fl2va", "transformer", "transformer_ref"),
        ("ref2va", "transformer_ref", "transformer"),
    ],
)
def test_pipeline_rejects_online_quantization_only_for_selected_offline_component(
    task_type: str, component: str, other: str
) -> None:
    description = ("ascend_int8", {"transformer_blocks.0.attn.to_q.weight": "W8A8_DYNAMIC"})
    pipeline = _new_pipeline("cpu", task_type, {other: description}, online=True)
    assert pipeline.checkpoint_components()[0].name == component
    with pytest.raises(ValueError, match="Disable dit_online_quantization"):
        _new_pipeline("cpu", task_type, {component: description}, online=True)


def test_pipeline_rejects_offset_declaration_without_quantized_weight() -> None:
    description = {
        "transformer_blocks.0.attn.to_q.weight": "W8A8_DYNAMIC",
        "transformer_blocks.0.attn.to_k.weight_offset": "W8A8_DYNAMIC",
    }
    with pytest.raises(ValueError, match=r"to_k\.weight_offset requires a W8A8_DYNAMIC declaration for .*to_k\.weight"):
        _new_pipeline("cpu", "fl2va", {"transformer": ("ascend_int8", description)})


@pytest.mark.parametrize(
    ("task_type", "component", "other"),
    [
        ("fl2va", "transformer", "transformer_ref"),
        ("ref2va", "transformer_ref", "transformer"),
    ],
)
def test_pipeline_loads_exported_transformer_and_requires_declared_offset(
    tmp_path: Path, task_type: str, component: str, other: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an available Ascend NPU")
    import xllm_kernel
    from diffusers import MiniMaxH3Transformer3DModel

    # Keep the kernels already selected by the shared pytest runtime.
    monkeypatch.setattr(xllm_kernel, "initialize", lambda **_options: None)
    device = f"npu:{torch.npu.current_device()}"
    source, output = tmp_path / "model", tmp_path / "offline"
    source.mkdir()
    (source / "model_index.json").write_text(
        json.dumps(
            {
                component: ["diffusers", "MiniMaxH3Transformer3DModel"],
            }
        )
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = MiniMaxH3Transformer3DModel(
            num_attention_heads=4,
            attention_head_dim=32,
            hidden_size=128,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=256,
            in_channels=4,
            audio_in_channels=8,
            patch_size=(1, 2, 2),
            freq_dim=32,
            time_embed_hidden_dim=128,
            time_embed_dim=64,
            rope_freq_dim=4,
        )
    component_dir = source / component
    model.save_config(component_dir)
    filename = "diffusion_pytorch_model.safetensors"
    save_file(model.state_dict(), component_dir / filename)
    export_minimax_h3(source, output, [component])

    path = output / component
    description = json.loads((path / "quant_model_description.json").read_text())
    metadata = {component: ("ascend_int8", description), other: ("ascend_int4", {})}
    name = "transformer_blocks.0.attn.to_q.weight"
    pipeline = _new_pipeline(device, task_type, metadata)
    with safe_open(path / filename, framework="pt") as shard:
        pipeline.load_component(pipeline.checkpoint_components()[0].name, str(path), [shard])
        serialized_weight = shard.get_tensor(name)
        scale = shard.get_tensor(f"{name}_scale")

    projection = pipeline._denoiser.model.transformer_blocks[0].attn.to_q
    assert isinstance(projection, W8A8ParallelLinear)
    assert projection.weight.dtype == torch.int8
    torch.testing.assert_close(projection.weight_scale.cpu(), scale, rtol=0, atol=0)
    assert isinstance(pipeline._denoiser.model.token_refiner.refiner_blocks[0].attn.to_q, ParallelLinear)
    assert pipeline._denoiser.model.token_refiner.refiner_blocks[0].attn.to_q.weight.dtype == torch.bfloat16
    hidden = torch.randn(8, 128, generator=torch.Generator().manual_seed(42)).bfloat16()
    expected = F.linear(hidden, (serialized_weight.float() * scale[:, None]).bfloat16())
    actual = projection(hidden.to(device)).cpu()
    assert ((actual.float() - expected.float()).norm() / expected.float().norm()).item() < 0.02

    description[f"{name}_offset"] = "W8A8_DYNAMIC"
    pipeline = _new_pipeline(device, task_type, metadata)
    with (
        safe_open(path / filename, framework="pt") as shard,
        pytest.raises(ValueError, match=r"Missing DiT weights in .*to_q\.weight_offset"),
    ):
        pipeline.load_component(pipeline.checkpoint_components()[0].name, str(path), [shard])


def test_serialized_row_projection_reduces_across_ranks() -> None:
    if os.environ.get("XLLM_TEST_NPU") != "1" or os.environ.get("WORLD_SIZE") not in {"4", "8"}:
        pytest.skip("requires torchrun with four or eight idle NPUs")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        rank, size = dist.get_rank(), dist.get_world_size()

        def reduce(value: torch.Tensor) -> torch.Tensor:
            dist.all_reduce(value)
            return value

        model = nn.Sequential(
            W8A8ParallelLinear(
                nn.Linear(256, 256, device="meta"),
                TensorParallel(rank, size, reduce, nn.Identity()),
                row=True,
                serialized=True,
            )
        )
        generator = torch.Generator().manual_seed(75)
        weight = torch.randint(-64, 65, (256, 256), generator=generator, dtype=torch.int8)
        scale = torch.linspace(0.001, 0.008, 256)
        bias = torch.linspace(-2, 1, 256, dtype=torch.bfloat16)
        hidden = torch.randn(8, 256, generator=generator).bfloat16()
        hidden[0].zero_()
        shard = _TensorShard({"0.weight": weight, "0.weight_scale": scale, "0.bias": bias})
        load_component_weights(model, [shard], device, _bf16_dtype)
        expected = F.linear(hidden, (weight.float() * scale[:, None]).bfloat16()) + bias
        actual = model(hidden.chunk(size, dim=1)[rank].contiguous().to(device)).cpu()
        torch.testing.assert_close(actual[0], bias, rtol=0, atol=0)
        assert ((actual.float() - expected.float()).norm() / expected.float().norm()).item() < 0.02
    finally:
        dist.destroy_process_group()

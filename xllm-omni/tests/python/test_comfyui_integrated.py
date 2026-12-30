# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
"""CPU-only plugin checks with a local ComfyUI checkout; see apps/comfyui/README.md."""

import asyncio
import gc
import json
import sys
import weakref
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(
    find_spec("comfy") is None or find_spec("xllm_nodes") is None, reason="requires the standalone ComfyUI environment"
)

_CPU = torch.device("cpu")
_WEIGHTS = "diffusion_pytorch_model.safetensors"
_WORKFLOWS = Path(__file__).resolve().parents[2] / "apps/comfyui/workflows"


@pytest.fixture(autouse=True)
def _cpu_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from comfy.cli_args import args

    monkeypatch.setattr(args, "cpu", True)


@pytest.mark.parametrize("owner", ["original", "clone", "no_pre_run"])
def test_sampling_cleanup_without_detach(owner: str) -> None:
    from comfy.model_patcher import ModelPatcher
    from xllm_nodes.integrated.base import IntegratedDiT, bind_model

    class _LocalDiT(IntegratedDiT):
        dtype = torch.float32

        def __init__(self) -> None:
            super().__init__()
            self.loads = self.unloads = 0
            self.weight: torch.Tensor | None = None

        def load(self) -> None:
            self.loads += 1
            self.weight = torch.tensor(self.loads)

        def unload(self) -> None:
            self.unloads += 1
            self.weight = None

        def forward_step(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> torch.Tensor:
            assert self.weight is not None
            return x * self.weight

    adapter = _LocalDiT()
    original = bind_model(ModelPatcher(torch.nn.Module(), _CPU, _CPU), adapter)
    patcher = original.clone() if owner == "clone" else original
    for generation in (1, 2):
        if owner != "no_pre_run":
            patcher.pre_run()
        assert patcher.model.diffusion_model(torch.tensor(3), torch.tensor(2)).item() == 3 * generation
        idle = original.clone()
        idle_ref = weakref.ref(idle)
        idle.cleanup()
        del idle
        gc.collect()
        assert idle_ref() is None
        assert adapter.loads == generation and adapter.unloads == generation - 1
        assert patcher.model.diffusion_model(torch.tensor(3), torch.tensor(1)).item() == 3 * generation
        patcher.cleanup()
        assert adapter.weight is None
        patcher.cleanup()
        assert adapter.loads == adapter.unloads == generation
    patcher.detach()
    assert adapter.unloads == 2
    patcher.pre_run()
    patcher.model.diffusion_model(torch.tensor(3), torch.tensor(1))
    patcher.detach()
    patcher.cleanup()
    assert adapter.weight is None and adapter.loads == adapter.unloads == 3


def test_checkpoint_uses_one_manifest_for_size_and_load(tmp_path: Path) -> None:
    from comfy.model_patcher import ModelPatcher
    from xllm_nodes.integrated.base import IntegratedDiT
    from xllm_nodes.integrated.checkpoint import Checkpoint

    first, second = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file({"a": torch.ones(1), "b": torch.zeros(1)}, first)
    save_file({"c": torch.ones(2)}, second)
    (tmp_path / "unrelated.safetensors").write_bytes(bytes(4072))
    index = tmp_path / f"{_WEIGHTS}.index.json"
    index.write_text(json.dumps({"weight_map": {"a": first.name, "b": first.name, "c": second.name}}))
    checkpoint = Checkpoint(tmp_path)
    patcher = ModelPatcher(torch.nn.Module(), _CPU, _CPU, size=checkpoint.size)
    assert patcher.model_size() == first.stat().st_size + second.stat().st_size
    index.unlink()  # A second resolution would select the missing single-file checkpoint.
    with checkpoint.open(IntegratedDiT.check_interrupt) as shards:
        assert [set(shard.keys()) for shard in shards] == [{"a", "b"}, {"c"}]
    for shard in shards:
        with pytest.raises(SafetensorError, match="closed"):
            shard.keys()


def test_h3_placement_matches_lazy_load(tmp_path: Path) -> None:
    pytest.importorskip("xllm_omni", reason="requires the integrated backend")
    from xllm_nodes.minimax_h3.dit import load_model

    (tmp_path / "config.json").write_text(json.dumps({"_class_name": "MiniMaxH3Transformer3DModel"}))
    path = tmp_path / "a.safetensors"
    save_file({"a": torch.ones(1), "b": torch.zeros(2)}, path)
    (tmp_path / "extra.safetensors").write_bytes(bytes(4072))
    index = tmp_path / f"{_WEIGHTS}.index.json"
    index.write_text(json.dumps({"weight_map": {"a": path.name, "b": path.name}}))
    patcher = load_model(tmp_path, cpu_offload_blocks=16)
    assert patcher.model_size() == path.stat().st_size
    adapter = patcher.model.diffusion_model
    assert adapter._session is None
    index.unlink()
    with adapter._checkpoint.open(adapter.check_interrupt) as shards:
        (shard,) = shards
        assert set(shard.keys()) == {"a", "b"}
    patcher.cleanup()
    patcher.detach()


def test_single_file_closes_on_interruption(tmp_path: Path) -> None:
    from xllm_nodes.integrated.base import IntegratedDiT
    from xllm_nodes.integrated.checkpoint import Checkpoint

    path = tmp_path / _WEIGHTS
    save_file({"weight": torch.ones(2)}, path)
    (tmp_path / "ignored.safetensors").write_bytes(bytes(4072))
    checkpoint = Checkpoint(tmp_path)
    assert checkpoint.size == path.stat().st_size
    with pytest.raises(InterruptedError), checkpoint.open(IntegratedDiT.check_interrupt) as shards:
        (shard,) = shards
        torch.testing.assert_close(shard.get_tensor("weight"), torch.ones(2))
        raise InterruptedError
    with pytest.raises(SafetensorError, match="closed"):
        shard.keys()


def test_interrupt_before_second_shard(tmp_path: Path) -> None:
    from xllm_nodes.integrated.checkpoint import Checkpoint

    save_file({"a": torch.ones(1)}, tmp_path / "a.safetensors")
    (tmp_path / "b.safetensors").write_bytes(b"not a checkpoint")
    mapping = {"a": "a.safetensors", "b": "b.safetensors"}
    (tmp_path / f"{_WEIGHTS}.index.json").write_text(json.dumps({"weight_map": mapping}))
    calls = 0

    def _interrupt() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError), Checkpoint(tmp_path).open(_interrupt):
        pytest.fail("opened all shards despite interruption")


@pytest.mark.parametrize("mapping", [{}, {"a": "../a.safetensors"}, {"a": "bad.bin"}])
def test_invalid_manifest(tmp_path: Path, mapping: dict[str, str]) -> None:
    from xllm_nodes.integrated.checkpoint import Checkpoint

    (tmp_path / f"{_WEIGHTS}.index.json").write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="Invalid checkpoint shard index"):
        Checkpoint(tmp_path)


def test_text_encoder_index_and_incomplete_checkpoint(tmp_path: Path) -> None:
    from xllm_nodes.integrated.checkpoint import Checkpoint

    path = tmp_path / "text-1.safetensors"
    save_file({"embedding": torch.ones(2)}, path)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"embedding": path.name}}))
    with Checkpoint(tmp_path, index_name=index.name).open() as shards:
        assert shards[0].keys() == ["embedding"]
    index.write_text(json.dumps({"weight_map": {"missing": path.name}}))
    with pytest.raises(ValueError, match="Incomplete checkpoint"), Checkpoint(tmp_path, index_name=index.name).open():
        pytest.fail("accepted a missing tensor")


def test_registered_workflow_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm_nodes import comfy_entrypoint

    monkeypatch.setitem(sys.modules, "xllm_omni", None)
    monkeypatch.setitem(sys.modules, "xllm_nodes.minimax_h3.dit", None)
    monkeypatch.setitem(sys.modules, "xllm_nodes.minimax_h3.vae", None)
    monkeypatch.setitem(sys.modules, "xllm_nodes.wan.dit", None)
    extension = asyncio.run(comfy_entrypoint())
    nodes = asyncio.run(extension.get_node_list())
    expected = set()
    for workflow in _WORKFLOWS.glob("*_api.json"):
        graph = json.loads(workflow.read_text())
        for node in graph.values():
            if node["class_type"].startswith("XLLM"):
                expected.add(node["class_type"])
    assert len(nodes) == len(expected)
    by_id = {node.define_schema().node_id: node for node in nodes}
    assert set(by_id) == expected
    server = by_id["XLLMServer"].execute("http://localhost:8000", "minimax-h3", 30)[0]
    assert server.model == "minimax-h3" and server.timeout_seconds == 30


def test_wan22_expert_handoff() -> None:
    from comfy.model_sampling import ModelSamplingDiscreteFlow
    from comfy.samplers import calculate_sigmas

    graph = json.loads((_WORKFLOWS / "wan22_i2v_integrated_api.json").read_text())
    high, low = graph["11"]["inputs"], graph["12"]["inputs"]
    assert low["latent_image"] == ["11", 0]
    assert high["return_with_leftover_noise"] == "enable" and low["add_noise"] == "disable"
    for key in ("steps", "sampler_name", "scheduler"):
        assert high[key] == low[key]
    high_model = graph[high["model"][0]]["inputs"]
    low_model = graph[low["model"][0]]["inputs"]
    assert high_model["shift"] == low_model["shift"]
    sampling = ModelSamplingDiscreteFlow()
    sampling.set_parameters(shift=high_model["shift"])
    sigmas = calculate_sigmas(sampling, high["scheduler"], high["steps"])
    split = int((sampling.timestep(sigmas[:-1]) >= 0.9 * sampling.multiplier).sum())
    assert high["end_at_step"] == low["start_at_step"] == split
    assert high["start_at_step"] == 0 and low["end_at_step"] == high["steps"]


@pytest.mark.parametrize("use_clip", [True, False])
def test_wan_conditioning_and_cfg_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_clip: bool) -> None:
    from comfy import model_management
    from xllm_nodes.wan import dit
    from xllm_nodes.wan.nodes import XLLMWan21Loader, XLLMWan22Loader

    metadata = {"_class_name": "WanTransformer3DModel", "in_channels": 36, "image_dim": 1280 if use_clip else None}
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    save_file({"weight": torch.ones(1)}, tmp_path / _WEIGHTS)
    loader, other = (XLLMWan21Loader, XLLMWan22Loader) if use_clip else (XLLMWan22Loader, XLLMWan21Loader)
    with pytest.raises(ValueError, match="Expected an unquantized"):
        other.execute(str(tmp_path))
    with monkeypatch.context() as placement:
        placement.setattr(model_management, "get_torch_device", lambda: SimpleNamespace(type="npu"))
        patcher = loader.execute(str(tmp_path)).result[0]
    adapter = patcher.model.diffusion_model
    assert patcher.model_size() == (tmp_path / _WEIGHTS).stat().st_size
    noise = torch.zeros(2, 16, 1, 2, 2)
    condition = patcher.model.concat_cond(noise=noise, device=_CPU, concat_latent_image=torch.zeros_like(noise))
    assert condition.shape == (2, 20, 1, 2, 2) and adapter._session is None

    grids = []
    batches = []

    class _Transformer:
        def prepare_rotary(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            grids.append(x.shape[2:])
            return torch.ones(1), torch.zeros(1)

        def __call__(self, **kwargs: Any) -> tuple[torch.Tensor]:
            sample = kwargs["hidden_states"]
            batch = sample.size(0)
            batches.append(batch)
            assert kwargs["timestep"].shape == (batch,)
            assert kwargs["encoder_hidden_states"].shape == (batch, 512, 4096)
            clip = kwargs["encoder_hidden_states_image"]
            assert (clip is not None) == use_clip
            if use_clip:
                assert clip.shape == (batch, 257, 1280)
                torch.testing.assert_close(clip[:, 0, 0], kwargs["timestep"])
            value = kwargs["encoder_hidden_states"][:, 0, 0] + kwargs["timestep"]
            return (sample[:, :16] + value[:, None, None, None, None],)

    def load_transformer(path: str, shards: list[Any], device: Any, tp: Any, sp: Any, **kwargs: Any) -> _Transformer:
        assert path == str(tmp_path) and device.type == "npu"
        assert shards[0].keys() == ["weight"]
        assert kwargs == {
            "use_clip": use_clip,
            "comfyui_bf16": True,
            "laser_attention_enabled": False,
            "prepare_laser_attention": True,
        }
        return _Transformer()

    # Exercise the real lazy loader without requiring xLLM in this CPU-only plugin test.
    backend = SimpleNamespace(load_transformer=load_transformer)
    monkeypatch.setitem(sys.modules, "xllm_omni.python.dit.models.transformers.wan_i2v", backend)
    monkeypatch.setattr(dit, "single_device_parallel", lambda: (None, None))
    monkeypatch.setattr(dit, "find_spec", lambda name: object() if name == "mindiesd" else None)
    x = torch.cat((noise, condition), dim=1)
    timestep = torch.tensor([3.0, 7.0])
    image = timestep[:, None, None].expand(-1, 257, 1280) if use_clip else None
    context = torch.tensor([10.0, 20.0])[:, None, None].expand(-1, 512, 4096)
    with pytest.raises(ValueError, match="CLIP Vision"):
        adapter(x, timestep, context=context, clip_fea=None if use_clip else context, transformer_options={})
    if use_clip:
        with pytest.raises(ValueError, match="512"):
            adapter(x, timestep, context=context[:, :511], clip_fea=image)
    with pytest.raises(ValueError, match="timestep"):
        adapter(x, timestep[:1], context=context, clip_fea=image)
    with pytest.raises(ValueError, match="patches"):
        adapter(x, timestep, context=context, clip_fea=image, transformer_options={"patches": {"attn1_patch": [1]}})
    assert adapter._session is None
    for order in ([0, 1], [1, 0], [1]):
        result = adapter(
            x[order],
            timestep[order],
            context=context[order],
            clip_fea=image[order] if use_clip else None,
            transformer_options={},
        )
        torch.testing.assert_close(result, (noise + torch.tensor([13.0, 27.0])[:, None, None, None, None])[order])
    assert batches == [2, 2, 1]
    assert grids == [(1, 2, 2)]
    adapter(torch.cat((x, x), dim=-1), timestep, context=context, clip_fea=image)
    assert grids == [(1, 2, 2), (1, 2, 4)]
    patcher.cleanup()
    assert adapter._session is None


@pytest.mark.parametrize("use_clip", [True, False], ids=["wan21", "wan22"])
@torch.inference_mode()
def test_wan_bf16_prediction_matches_comfyui(monkeypatch: pytest.MonkeyPatch, use_clip: bool) -> None:
    pytest.importorskip("xllm_omni")
    from comfy.ldm.wan.model import WanModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    from xllm_nodes.integrated.base import single_device_parallel

    from xllm_omni.python.dit.models.transformers import wan_i2v

    torch.manual_seed(42)
    native = WanModel(
        model_type="i2v" if use_clip else "t2v",
        in_dim=36,
        dim=64,
        ffn_dim=128,
        text_dim=32,
        num_heads=1,
        num_layers=1,
        dtype=torch.bfloat16,
        operations=torch.nn,
    ).eval()
    # The native constructor leaves modulation tables for the checkpoint to fill.
    native.blocks[0].modulation.normal_()
    native.head.modulation.normal_()
    native.patch_embedding.bfloat16().float()
    model = wan_i2v.WanI2VTransformer(
        in_channels=36,
        out_channels=16,
        num_attention_heads=1,
        attention_head_dim=64,
        ffn_dim=128,
        text_dim=32,
        num_layers=1,
        image_dim=1280 if use_clip else None,
        added_kv_proj_dim=64 if use_clip else None,
    )
    _, model._sp = single_device_parallel()
    # One video token has zero position. Substitute CPU attention for the NPU kernel.
    wan_i2v._configure_comfyui_bf16(model, None, lambda states, rotary: states)
    model.load_state_dict(convert_wan_transformer_to_diffusers(native.state_dict()), assign=True)
    model.eval()

    def attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        tensors = (tensor.transpose(1, 2) for tensor in (query, key, value))
        return torch.nn.functional.scaled_dot_product_attention(*tensors).transpose(1, 2)

    monkeypatch.setattr(wan_i2v, "_attention", attention)
    x = torch.randn(2, 36, 1, 2, 2, dtype=torch.bfloat16)
    timestep = torch.tensor([1000.0, 895.16125])
    text = torch.randn(2, 512, 32, dtype=torch.bfloat16)
    image = torch.randn(2, 257, 1280, dtype=torch.bfloat16) if use_clip else None
    expected = native(x, timestep, text, clip_fea=image)
    actual = model(x, timestep, text, image, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

# Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0
"""CPU-only plugin checks with a local ComfyUI checkout; see apps/comfyui/README.md."""

import asyncio
import gc
import json
import weakref
from importlib.util import find_spec
from pathlib import Path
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
    import sys

    from xllm_nodes import comfy_entrypoint

    monkeypatch.setitem(sys.modules, "xllm_omni", None)
    monkeypatch.setitem(sys.modules, "xllm_nodes.minimax_h3.dit", None)
    monkeypatch.setitem(sys.modules, "xllm_nodes.minimax_h3.vae", None)
    monkeypatch.setitem(sys.modules, "xllm_nodes.wan.dit", None)
    extension = asyncio.run(comfy_entrypoint())
    nodes = asyncio.run(extension.get_node_list())
    workflows = Path(__file__).resolve().parents[2] / "apps/comfyui/workflows"
    expected = set()
    for workflow in workflows.glob("*_api.json"):
        graph = json.loads(workflow.read_text())
        for node in graph.values():
            if node["class_type"].startswith("XLLM"):
                expected.add(node["class_type"])
    assert len(nodes) == len(expected)
    by_id = {node.define_schema().node_id: node for node in nodes}
    assert set(by_id) == expected
    server = by_id["XLLMServer"].execute("http://localhost:8000", "minimax-h3", 30)[0]
    assert server.model == "minimax-h3" and server.timeout_seconds == 30

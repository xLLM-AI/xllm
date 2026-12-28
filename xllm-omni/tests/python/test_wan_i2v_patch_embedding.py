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

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.nn import functional as F

from xllm_omni.python.dit.models.transformers import wan_i2v as wan
from xllm_omni.python.dit.models.transformers.wan_i2v import WanI2VTransformer, _WanDownMMAR
from xllm_omni.python.dit.parallel import ParallelLinear, SequenceParallel, TensorParallel
from xllm_omni.python.dit.pipelines import wan_i2v as pipeline


@pytest.mark.parametrize("sp_size", [2, 4])
@pytest.mark.parametrize(
    "case",
    [
        "on",
        "off",
        "mixed",
        "missing",
        "empty",
        "comm_error",
        "unsupported",
        "probe_error",
        "config_error",
        "width",
        "online",
        "serialized",
        "invalid_quant",
        "laser",
        "rainfusion",
        "invalid_rain",
        "uniform_w8a8",
    ],
)
def test_wan_load_consensus(sp_size: int, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    world = 2 * sp_size
    peer = local()
    barrier = Barrier(world, timeout=5)
    calls = [[] for _ in range(world)]
    values: dict[tuple[int, int], torch.Tensor] = {}

    def gather(value: torch.Tensor, axis: str) -> torch.Tensor:
        rank = peer.rank
        step = len(calls[rank])
        calls[rank].append(axis)
        values[step, rank] = value
        barrier.wait()
        ranks = range(rank & ~1, (rank & ~1) + 2) if axis == "tp" else range(rank % 2, world, 2)
        return torch.cat([values[step, i] for i in ranks], dim=-1 if axis == "tp" else 1)

    def config(path: str) -> dict[str, Any]:
        if peer.case == "config_error":
            raise OSError("unreadable config")
        return dict(
            in_channels=36,
            out_channels=16,
            image_dim=1280,
            added_kv_proj_dim=5120,
            num_attention_heads=40,
            attention_head_dim=128,
            num_layers=40,
            text_dim=4096,
            patch_size=[1, 2, 2],
            ffn_dim=8192 if peer.case == "width" else 13824,
        )

    def capable(device: torch.device) -> bool:
        assert case not in ("off", "mixed", "missing", "uniform_w8a8")
        if peer.case == "probe_error":
            raise RuntimeError("probe failed")
        return peer.case != "unsupported"

    class Prepared(Exception):
        pass

    def initialize(*, operations: tuple[str, ...], **kwargs: Any) -> None:
        raise Prepared("matmul_all_reduce" in operations)

    device = SimpleNamespace(type="npu")
    monkeypatch.setattr(
        pipeline, "torch", SimpleNamespace(device=lambda _: device, float32=torch.float32, bfloat16=torch.bfloat16)
    )
    monkeypatch.setattr(
        wan,
        "torch",
        SimpleNamespace(float32=torch.float32, tensor=lambda data, **kw: torch.tensor(data, dtype=kw["dtype"])),
    )

    def getenv(key: str, default: str | None = None) -> str | None:
        if key == "XLLM_WAN21_FFN_MMAR":
            return "0" if peer.case in ("off", "mixed") else "1"
        return default

    def comm_name() -> str:
        if peer.case == "comm_error":
            raise RuntimeError("name unavailable")
        return "" if peer.case == "empty" else "native"

    monkeypatch.setattr(pipeline, "os", SimpleNamespace(getenv=getenv))
    monkeypatch.setattr(wan, "_supports_mmar", capable)
    monkeypatch.setattr(wan, "_load_kernel_package", lambda: SimpleNamespace(initialize=initialize))
    monkeypatch.setattr(WanI2VTransformer, "load_config", staticmethod(config))

    def run(rank: int) -> str:
        peer.rank = rank
        peer.case = case if rank == world - 1 or case in ("off", "uniform_w8a8") else "on"
        quant = None
        rain = None
        if peer.case in ("serialized", "invalid_quant"):
            names = {"blocks.0.ffn.net.2.weight": "w8a8_dynamic"} if peer.case == "serialized" else {}
            quant = {"transformer": ("ascend_int8", names)}
        if peer.case in ("rainfusion", "invalid_rain"):
            rain = dict(version="rain_fusion", sparsity=0.5, start_step=-1 if peer.case == "invalid_rain" else 1)
        try:
            model = pipeline.WanI2VPipeline(
                "cpu",
                rank == 0,
                rank % 2,
                2,
                rank // 2,
                sp_size,
                0,
                1,
                lambda x: x,
                lambda x: gather(x, "tp"),
                lambda x: gather(x, "sp"),
                lambda x, _: x,
                lambda x: x,
                tp_comm_name=None if peer.case == "missing" else comm_name,
                w8a8_enabled=peer.case in ("online", "uniform_w8a8"),
                component_quantization=quant,
                laser_attention_enabled=peer.case == "laser",
                rainfusion=rain,
            )
            model.load_component("transformer", "unused", [])
        except Prepared as result:
            return "fused" if result.args[0] else "ordinary"
        except RuntimeError as error:
            assert "Wan load" in str(error)
            return "reject"
        pytest.fail("unexpected model construction")

    with ThreadPoolExecutor(world) as pool:
        results = list(pool.map(run, range(world)))
    incompatible = case in ("online", "serialized", "invalid_quant", "laser", "rainfusion", "invalid_rain")
    reject = incompatible or case in ("width", "config_error", "probe_error", "comm_error")
    assert results == ["reject" if reject else "fused" if case == "on" else "ordinary"] * world
    assert calls == [["tp", "sp"] * (1 if incompatible else 2)] * world


@pytest.mark.parametrize("sp_size", [2, 4])
@torch.no_grad()
def test_wan_down_collective_follows_request_not_local_operands(sp_size: int) -> None:
    down = _WanDownMMAR("native", sp_size)
    tp = TensorParallel(0, 2, lambda y: y * 2, lambda y: y)
    module = ParallelLinear(torch.nn.Linear(4, 3), tp, row=True, row_matmul=down)
    module.load_state_dict({"weight": torch.ones(3, 2), "bias": torch.ones(3)}, assign=True)
    states = torch.ones(1, 2)
    for frames, height, width, cache_dit in ((9, 480, 832, False), (17, 832, 480, False), (17, 480, 832, True)):
        down.select(17, 480, 832, cache_dit=False)
        with pytest.raises(RuntimeError, match="Invalid Wan FFN MMAR"):
            module(states)
        down.select(frames, height, width, cache_dit=cache_dit)
        torch.testing.assert_close(module(states), torch.full((1, 3), 5.0))


@pytest.mark.parametrize("use_clip", [True, False], ids=["wan21", "wan22"])
@pytest.mark.parametrize(
    ("frames", "height", "width", "frames_per_rank"),
    [
        (3, 4, 6, [3]),
        (4, 4, 6, [2, 2]),
        (5, 4, 6, [2, 2, 2, 1]),
        (1, 4, 6, [1, 1, 1, 1, 1, 1, 0, 0]),
        (5, 6, 6, [1, 2, 1, 1, 2, 1, 1, 1]),
    ],
)
@torch.inference_mode()
def test_patch_embedding_matches_full_projection(
    use_clip: bool, frames: int, height: int, width: int, frames_per_rank: list[int]
) -> None:
    torch.manual_seed(42)
    model = WanI2VTransformer(
        in_channels=36,
        out_channels=16,
        num_attention_heads=8,
        attention_head_dim=16,
        text_dim=32,
        freq_dim=16,
        ffn_dim=256,
        num_layers=1,
        image_dim=8 if use_clip else None,
        added_kv_proj_dim=128 if use_clip else None,
    ).eval()
    hidden = torch.randn(2, 36, frames, height, width)
    full = model.patch_embedding(hidden)
    tokens = full.flatten(2).transpose(1, 2)
    size = len(frames_per_rank)
    padded = F.pad(tokens, (0, 0, 0, -tokens.size(1) % size))
    observed = []

    def record_frames(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        assert inputs[0].is_contiguous()
        observed.append(inputs[0].size(2))

    model.patch_embedding.register_forward_pre_hook(record_frames)
    shards = []
    for rank, expected in enumerate(padded.chunk(size, dim=1)):
        model._sp = SequenceParallel(rank, size, lambda x: x, lambda x, scatter_heads: x)
        observed.clear()
        states, grid = model._embed_patches(hidden)
        count = frames_per_rank[rank]
        assert observed == ([count] if count else [])
        assert grid == full.shape[2:]
        assert states.is_contiguous()
        torch.testing.assert_close(states, expected, rtol=0, atol=0)
        shards.append(states)

    gathered = torch.cat(shards, dim=1)
    torch.testing.assert_close(gathered[:, : tokens.size(1)], tokens, rtol=0, atol=0)
    assert gathered[:, tokens.size(1) :].count_nonzero() == 0

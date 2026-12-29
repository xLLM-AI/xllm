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


@pytest.mark.parametrize("tp_size", [1, 2])
def test_wan_kv_constructor_vote(tp_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV", "1")
    calls = []

    def gather(value: torch.Tensor, axis: int) -> torch.Tensor:
        calls.append(axis)
        return torch.cat([value, value], dim=axis)

    pipeline.WanI2VPipeline(
        "cpu",
        True,
        0,
        tp_size,
        0,
        2,
        0,
        1,
        lambda x: x,
        lambda x: gather(x, -1),
        lambda x: gather(x, 1),
        lambda x, _: x,
        lambda x: x,
    )
    assert calls == ([] if tp_size == 1 else [-1, 1])


@pytest.mark.parametrize("tp_size,sp_size", [(2, 1), (4, 1), (2, 2), (2, 4)])
@pytest.mark.parametrize(
    "case",
    [
        "on",
        "off",
        "mixed",
        "kv_parent",
        "kv_cached",
        "kv_sp",
        "kv_inert",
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
        "uniform_partial",
        "uniform_all_down",
        "uniform_laser",
        "uniform_rain",
        "uniform_dual",
        "uniform_width",
    ],
)
def test_wan_load_consensus(tp_size: int, sp_size: int, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    world = tp_size * sp_size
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
        start = rank - rank % tp_size
        ranks = range(start, start + tp_size) if axis == "tp" else range(rank % tp_size, world, tp_size)
        return torch.cat([values[step, i] for i in ranks], dim=-1 if axis == "tp" else 1)

    def config(path: str) -> dict[str, Any]:
        if peer.case == "config_error":
            raise OSError("unreadable config")
        return dict(
            in_channels=36,
            out_channels=16,
            image_dim=None if case == "uniform_dual" else 1280,
            added_kv_proj_dim=None if case == "uniform_dual" else 5120,
            num_attention_heads=40,
            attention_head_dim=128,
            num_layers=40,
            text_dim=4096,
            patch_size=[1, 2, 2],
            ffn_dim=8192 if peer.case in ("width", "uniform_width") else 13824,
        )

    def capable() -> bool:
        assert case not in ("off", "mixed", "missing", "uniform_all_down")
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
        if key == "XLLM_WAN21_REUSE_CONDITION_KV":
            return "0" if case == "kv_inert" or peer.case == "kv_parent" else "1"
        if key == "XLLM_WAN21_CACHE_DIT_REUSE_CONDITION_KV":
            if case == "kv_sp":
                return str(int(peer.rank >= (sp_size - 1) * tp_size))
            return "1" if peer.case in ("kv_cached", "kv_inert", "uniform_dual") else "0"
        if key == "XLLM_WAN21_FFN_MMAR":
            return "0" if case == "kv_cached" or peer.case in ("off", "mixed") else "1"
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
        peer.case = case if rank == world - 1 or case == "off" or case.startswith("uniform_") else "on"
        quant = None
        rain = None
        if peer.case in ("serialized", "invalid_quant", "uniform_partial", "uniform_all_down"):
            count = {"invalid_quant": 0, "uniform_all_down": 40}.get(peer.case, 1)
            names = {f"blocks.{i}.ffn.net.2.weight": "w8a8_dynamic" for i in range(count)}
            quant = {"transformer": ("ascend_int8", names)}
        if peer.case in ("rainfusion", "invalid_rain", "uniform_rain"):
            rain = dict(version="rain_fusion", sparsity=0.5, start_step=-1 if peer.case == "invalid_rain" else 1)
        try:
            model = pipeline.WanI2VPipeline(
                "cpu",
                rank == 0,
                rank % tp_size,
                tp_size,
                rank // tp_size,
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
                dual_transformer=case == "uniform_dual",
                laser_attention_enabled=peer.case in ("laser", "uniform_laser"),
                rainfusion=rain,
            )
            model.load_component("transformer_2" if case == "uniform_dual" else "transformer", "unused", [])
        except Prepared as result:
            return "fused" if result.args[0] else "ordinary"
        except RuntimeError as error:
            assert "Wan load" in str(error)
            return "reject"
        pytest.fail("unexpected model construction")

    with ThreadPoolExecutor(world) as pool:
        results = list(pool.map(run, range(world)))
    incompatible = case in ("online", "serialized", "invalid_quant", "laser", "rainfusion", "invalid_rain")
    incompatible |= case in ("kv_parent", "kv_cached") or (case == "kv_sp" and sp_size > 1)
    reject = incompatible or case in ("width", "config_error", "probe_error", "comm_error")
    fused = case in (
        "on",
        "kv_inert",
        "kv_sp",
        "uniform_w8a8",
        "uniform_partial",
        "uniform_laser",
        "uniform_rain",
        "uniform_dual",
        "uniform_width",
    )
    assert results == ["reject" if reject else "fused" if fused else "ordinary"] * world
    assert calls == [["tp", "sp"] * (1 if incompatible else 2)] * world


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_wan_down_dynamic_sum_and_bias(dtype: torch.dtype) -> None:
    def fused(x: torch.Tensor, weight: torch.Tensor, comm: str) -> torch.Tensor:
        assert comm == "native" and x.ndim == 2 and x.is_contiguous() and weight.t().is_contiguous()
        return (x @ weight) * 4

    down = _WanDownMMAR("native", fused)
    tp = TensorParallel(0, 4, lambda _: pytest.fail("unexpected ordinary reduce"), lambda y: y)
    for k, n in [(2, 3), (7, 5)]:
        module = ParallelLinear(torch.nn.Linear(4 * k, n), tp, row=True, row_matmul=down)
        weight = torch.arange(n * k, dtype=dtype).reshape(k, n).t()
        module.load_state_dict({"weight": weight, "bias": torch.ones(n, dtype=dtype)}, assign=True)
        for prefix in [(3,), (2, 5), (1, 3, 4)]:
            states = torch.arange(2 * k, dtype=dtype)[::2].expand(*prefix, k)
            torch.testing.assert_close(module(states), F.linear(states, weight) * 4 + 1, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="matching FP16 or BF16"):
            module(states.float())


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

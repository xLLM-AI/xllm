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

from contextlib import nullcontext
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

torch = pytest.importorskip("torch")

from xllm_kernel import Platform
from xllm_kernel.ops.attention.rainfusion import plan, tilelang
from xllm_kernel.ops.attention.rainfusion.backend import (
    SPARSE_MIDDLE_STEPS,
    MinimaxH3RainfusionRequest,
)


@pytest.mark.parametrize("heads, launches", [(4, 1), (7, 2), (14, 4)])
def test_attention_preserves_head_order_and_sp_padding(
    monkeypatch: pytest.MonkeyPatch, heads: int, launches: int
) -> None:
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=nullcontext), raising=False)
    rows, live_rows, packed_rows = 5, 3, 8
    query = torch.empty((1, rows, heads, plan.HEAD_DIM), dtype=torch.bfloat16)
    query.copy_(torch.arange(heads)[None, None, :, None])
    key, value = query + 16, query + 32
    request = MinimaxH3RainfusionRequest(
        geometry=plan.MinimaxH3RainfusionGeometry(total_rows=packed_rows, valid_rows=live_rows),
        workspace=Mock(),
        kernels=Mock(),
        selector=Mock(),
        attention_kernel=Mock(),
        device=query.device,
        output=torch.zeros((packed_rows, plan.ROW_WIDTH), dtype=query.dtype),
        policy=SPARSE_MIDDLE_STEPS,
    )
    groups: list[int] = []

    def run_group(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        start = len(groups) * plan.HEADS
        count = min(plan.HEADS, heads - start)
        for packed, original in zip((q, k, v), (query, key, value), strict=True):
            packed = packed.view(packed_rows, plan.HEADS, plan.HEAD_DIM)
            torch.testing.assert_close(packed[:live_rows, :count], original[0, :live_rows, start : start + count])
            assert packed[:live_rows, count:].count_nonzero() == 0
            assert packed[live_rows:].count_nonzero() == 0
        groups.append(count)
        request.output.copy_(v)

    monkeypatch.setattr(request, "_run_packed", run_group)
    actual = request.attention(query, key, value, live_rows)
    expected = value.clone()
    expected[:, live_rows:].zero_()
    assert len(groups) == launches
    torch.testing.assert_close(actual, expected)


def test_compilation_cache_keys_include_the_target_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tilelang, "_toolchain_identity", dict)

    a2 = tilelang._cache_identity("A2")
    a3 = tilelang._cache_identity("A3")

    assert a2["platform"] == "A2"
    assert a3["platform"] == "A3"
    assert tilelang._cache_key(a2) != tilelang._cache_key(a3)


def test_prepare_kernels_uses_the_selected_npu_without_external_chip_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    device_names = {0: "Ascend910_9391", 1: "Ascend910B2", 2: "Ascend910C", 3: "Ascend950"}
    get_device_name = Mock(side_effect=device_names.__getitem__)
    npu = SimpleNamespace(get_device_name=get_device_name, current_device=Mock(side_effect=[0, 1]))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(Platform, "get_npu_chip", Mock(return_value="unknown"))
    monkeypatch.setattr(Platform, "get_ascend_soc_generation", Mock(return_value=None))
    monkeypatch.setattr(tilelang, "_prepare_device_kernels", cache(tilelang._prepare_device_kernels.__wrapped__))
    compile_pair = Mock(return_value=(Path("selector.so"), Path("attention.so")))
    monkeypatch.setattr(tilelang, "_ensure_compiled_pair", compile_pair)
    monkeypatch.setattr(tilelang, "_NpuKernel", Mock())

    a3 = tilelang.prepare_kernels("npu", None)
    a2 = tilelang.prepare_kernels("privateuseone", None)
    assert tilelang.prepare_kernels("npu", 0) is a3
    assert tilelang.prepare_kernels("npu", 1) is a2
    tilelang.prepare_kernels("npu", 2)
    with pytest.raises(ValueError, match="Ascend950"):
        tilelang.prepare_kernels("npu", 3)

    assert get_device_name.call_args_list == [call(0), call(1), call(2), call(3)]
    assert compile_pair.call_args_list == [call("A3"), call("A2"), call("A3")]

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

import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from xllm.python.dit.parallel import TensorParallel, load_component_weights
from xllm.python.layers.npu.quantized_linear import W8A8ParallelLinear
from xllm.python.layers.parallel_linear import ParallelLinear


class _TensorShard:
    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        self._weights = weights

    def keys(self) -> list[str]:
        return list(self._weights)

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._weights[name]


def _bf16_dtype(_name: str) -> torch.dtype:
    return torch.bfloat16


def test_minimax_h3_imports_before_kernel_initialization() -> None:
    subprocess.run(
        [sys.executable, "-c", "from xllm.python.dit.models.transformers.minimax_h3 import MiniMaxH3Denoiser"],
        check=True,
        timeout=60,
    )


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

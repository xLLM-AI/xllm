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

"""Row-parallel weight preparation with private NPU formats disabled."""

import pytest
import torch

from xllm.python.layers import RowParallelLinear
from xllm.python.platform import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_npu(), reason="NPU weight layout")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_checkpoint_layout_eager_and_graph_replay(dtype: torch.dtype) -> None:
    import torch_npu

    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = False
    try:
        torch.manual_seed(2953)
        layer = RowParallelLinear(128, 64, 1, dtype=dtype, device="npu")
        weight = torch.randn(64, 128, dtype=dtype)
        layer.weight.data.copy_(weight)
        layer.process_weights_after_loading()
        layer.process_weights_after_loading()
        torch.testing.assert_close(layer.weight.cpu(), weight, rtol=0, atol=0)
        assert torch_npu.get_npu_format(layer.weight) == torch_npu.Format.ND

        value = torch.randn(7, 128, dtype=dtype, device="npu")
        for _ in range(3):
            layer(value)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = layer(value)
        for shift in (0.0, 0.5):
            value.copy_(torch.randn_like(value) + shift)
            graph.replay()
            torch.npu.synchronize()
            expected = torch.nn.functional.linear(value.cpu().float(), weight.float())
            tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
            torch.testing.assert_close(output.cpu().float(), expected, rtol=tolerance, atol=tolerance)
            torch.testing.assert_close(layer(value).cpu(), output.cpu(), rtol=0, atol=0)
    finally:
        torch.npu.config.allow_internal_format = previous == b"enable"

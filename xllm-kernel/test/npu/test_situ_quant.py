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

import pytest
import torch
from xllm_kernel.ops.activation.situ import situ_quant


@pytest.mark.parametrize("token_count,intermediate_size", [(0, 128), (1, 128), (64, 384), (128, 1536), (128, 3072)])
@pytest.mark.parametrize("limit", [None, 25.0])
def test_situ_quant(token_count: int, intermediate_size: int, limit: float | None) -> None:
    x = torch.randn(token_count, intermediate_size * 2, dtype=torch.bfloat16, device="npu")
    if token_count > 1:
        x[0].zero_()
    codes, scales = situ_quant(x, 4.0, limit)
    gate, up = x.float().chunk(2, -1)
    if limit is not None:
        up = limit * torch.tanh(up / limit)
    values = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * up
    peak = values.abs().amax(-1)
    expected_scale = torch.where(peak == 0, 1.0, peak / 127)
    expected = torch.round(values / expected_scale[:, None]).to(torch.int8)
    torch.testing.assert_close(scales.cpu(), expected_scale.cpu(), rtol=2e-4, atol=1e-6)
    torch.testing.assert_close(codes.cpu(), expected.cpu(), rtol=0, atol=1)

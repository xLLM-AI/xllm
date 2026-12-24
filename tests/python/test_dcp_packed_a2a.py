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

"""NPU tests for Triton DCP packed AllToAll pack + fused LSE combine.

Source: vllm-ascend ``tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sfa_cp_a2a.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

pytestmark = pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU unavailable")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("head_dim", "with_local"), [(128, True), (256, False), (512, False)])
def test_dcp_all_to_all_matches_softmax_merge(dtype: torch.dtype, head_dim: int, *, with_local: bool) -> None:
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import dcp_all_to_all

    torch.manual_seed(1)
    group = MagicMock()
    group.size.return_value = 4
    output = torch.randn(16, 8, head_dim, dtype=dtype, device="npu").transpose(0, 1)
    lse = torch.randn(16, 8, dtype=torch.float32, device="npu").mul_(8).t()
    lse[0, 0] = torch.nan
    lse[0, 4] = torch.inf
    lse[1, 5] = -torch.inf
    lse[3] = torch.tensor([70000.0, -70000.0, 0.0, -torch.inf] * 4, device="npu")
    lse[3, :2] += 1
    empty = torch.arange(8, device="npu") == 2
    current = (torch.randn_like(output[:, :4]), torch.randn_like(lse[:, :4])) if with_local else None
    with patch("torch.distributed.all_to_all_single", side_effect=lambda recv, send, **_: recv.copy_(send)):
        merged = dcp_all_to_all((output, lse.unsqueeze(-1)), group, current, empty)
    outputs = list(output.chunk(4, dim=1))
    lses = list(lse.masked_fill(empty[:, None], -torch.inf).chunk(4, dim=1))
    if current is not None:
        outputs.append(current[0])
        lses.append(current[1])
    output, lse = torch.stack(outputs), torch.stack(lses)
    finite = torch.isfinite(lse)
    safe_lse = lse.masked_fill(~finite, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(safe_lse, dim=0), nan=0.0)
    safe_output = torch.where(finite.unsqueeze(-1), output.float(), 0.0)
    expected = (safe_output * weights.unsqueeze(-1)).sum(0).to(output.dtype)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(merged, expected, atol=tol, rtol=tol)

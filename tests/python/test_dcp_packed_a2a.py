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

import pytest
import torch

pytestmark = pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU unavailable")


def _decode_packed_lse(send: torch.Tensor, head_dim: int) -> torch.Tensor:
    packed = send[..., head_dim:].float()
    if packed.shape[-1] == 1:
        return packed[..., 0]
    exponent_code = packed[..., 0]
    significand_hi = packed[..., 1]
    significand_mid = packed[..., 2]
    significand_lo = packed[..., 3]
    packed_valid = exponent_code != 0
    sign = torch.where(exponent_code < 0, -1.0, 1.0)
    exponent_magnitude = exponent_code.abs()
    significand = significand_hi * 65536.0 + significand_mid * 256.0 + significand_lo
    lse = sign * significand * torch.exp2(exponent_magnitude - 128.0 - 23.0)
    return torch.where(packed_valid, lse, torch.full_like(lse, float("nan")))


def _reference_merge(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    safe_lse = lse.masked_fill(~finite, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(safe_lse, dim=0), nan=0.0)
    safe_output = torch.where(finite.unsqueeze(-1), output.float(), 0.0)
    return (safe_output * weights.unsqueeze(-1)).sum(0).to(output.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_fused_combine_matches_softmax_merge(dtype: torch.dtype, head_dim: int) -> None:
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
        fused_dcp_lse_combine,
        pack_dcp_output_lse,
    )

    device = torch.device("npu")
    dcp_size = 4
    num_tokens = 8
    num_heads = 16
    my_rank = 1
    torch.manual_seed(1)
    outputs = [torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device=device) for _ in range(dcp_size)]
    lses = [torch.randn(num_tokens, num_heads, dtype=torch.float32, device=device) * 8.0 for _ in range(dcp_size)]
    lses[0][:] = float("nan")
    lses[1][0, 4] = float("inf")
    lses[2][1, 5] = float("-inf")
    recv = torch.stack([pack_dcp_output_lse(out, lse, dcp_size)[my_rank] for out, lse in zip(outputs, lses)])
    merged = fused_dcp_lse_combine(recv)
    torch.npu.synchronize()
    expected = _reference_merge(torch.stack(outputs), torch.stack(lses)).chunk(dcp_size, dim=1)[my_rank]
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(merged, expected, atol=tol, rtol=tol)


def test_fused_combine_includes_local_attention_contribution() -> None:
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import (
        fused_dcp_lse_combine,
        pack_dcp_output_lse,
    )

    device = torch.device("npu")
    dcp_size = 2
    num_tokens = 4
    num_heads = 4
    head_dim = 128
    my_rank = 1
    torch.manual_seed(3)
    outputs = [
        torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device) for _ in range(dcp_size)
    ]
    lses = [torch.randn(num_tokens, num_heads, dtype=torch.float32, device=device) for _ in range(dcp_size)]
    recv = torch.stack([pack_dcp_output_lse(out, lse, dcp_size)[my_rank] for out, lse in zip(outputs, lses)])
    local_heads = num_heads // dcp_size
    local_output = torch.randn(
        num_tokens,
        local_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    local_lse = torch.randn(num_tokens, local_heads, dtype=torch.float32, device=device)

    merged = fused_dcp_lse_combine(
        recv,
        local_output=local_output,
        local_lse=local_lse,
    )
    torch.npu.synchronize()

    shard_output = torch.stack(outputs).chunk(dcp_size, dim=2)[my_rank]
    shard_lse = torch.stack(lses).chunk(dcp_size, dim=2)[my_rank]
    expected = _reference_merge(
        torch.cat((shard_output, local_output.unsqueeze(0)), dim=0),
        torch.cat((shard_lse, local_lse.unsqueeze(0)), dim=0),
    )
    torch.testing.assert_close(merged, expected, atol=2e-2, rtol=2e-2)


def test_pack_accepts_noncontiguous_and_graph_lse() -> None:
    from xllm.python.kernels_npu.triton.dcp_packed_a2a import pack_dcp_output_lse

    device = torch.device("npu")
    dcp_size = 4
    num_tokens = 8
    num_heads = 16
    head_dim = 512
    torch.manual_seed(3)
    base = torch.randn(num_heads, num_tokens, head_dim, dtype=torch.bfloat16, device=device)
    output = base.permute(1, 0, 2)
    softmax_lse = torch.randn(1, num_tokens, num_heads, 1, dtype=torch.float32, device=device)[0]
    softmax_lse[:2, 7, 0] = torch.tensor([70000.0, -70000.0], device=device)
    send = pack_dcp_output_lse(output, softmax_lse, dcp_size)
    torch.npu.synchronize()
    packed = send.flatten(0, 1).transpose(0, 1)
    torch.testing.assert_close(packed[..., :head_dim], output, rtol=0, atol=0)
    torch.testing.assert_close(_decode_packed_lse(packed, head_dim), softmax_lse[..., 0], rtol=1e-5, atol=1e-5)

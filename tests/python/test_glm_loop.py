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

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from xllm.python.kernels_npu.mxfp import dynamic_mx_quant, format_cast_mxfp8_nz, quant_matmul_mx
from xllm.python.models import glm_loop as loop
from xllm.python.platform import current_platform
from xllm.python.registry import get_model_class


def test_loop_rejects_a3_before_reading_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_platform, "get_ascend_soc_generation", lambda: "a3")
    axes = dict(
        tp_size=8, tp_rank=3, ep_size=8, ep_rank=3, dp_size=1, cp_size=1, kv_split_size=1, layerwise_split_size=1
    )
    with pytest.raises(ValueError, match="Ascend A5"):
        get_model_class("glm_loop")({}, axes, torch.device("npu"))


def test_attention_projection_keeps_bf16_activation_and_group_scales() -> None:
    layer = loop._MxLinear(torch.device("cpu"))
    layer.weight = torch.ones(64, 2).to(torch.float8_e4m3fn)
    layer.scale = torch.tensor([[[127, 128], [128, 126]]], dtype=torch.uint8)
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    x[0, 0] = 1.625
    expected = x @ torch.tensor([[1, 2]] * 32 + [[2, 0.5]] * 32, dtype=torch.bfloat16)
    torch.testing.assert_close(loop._attention_linear(layer, x), expected, rtol=0, atol=0)


def test_two_cycle_prefill_preserves_causality_across_pages() -> None:
    metadata = SimpleNamespace(
        block_table=torch.tensor([[2, 0], [1, 3]]),
        kv_seq_lens_host_values=[3, 4],
        q_cu_seq_lens_host_values=[0, 2, 3],
        is_prefill=False,
        is_chunked_prefill=True,
    )
    requests = loop._request_rows(metadata, 2, 2, torch.device("cpu"))
    assert requests[0].slots.tolist() == [4, 5, 0]
    assert requests[1].slots.tolist() == [2, 3, 6, 7]
    keys = torch.arange(8, dtype=torch.bfloat16)[:, None]
    rope = torch.zeros_like(keys)
    indices = [torch.tensor([[0, 1, 2], [0, 1, 2]]), torch.tensor([[0, 1, 2, 3]])]
    out = loop._attend(
        torch.zeros(3, 1, 2, dtype=torch.bfloat16), (keys + 10, rope), (keys, rope), requests, indices, True, 1, 1.0
    )
    expected = torch.tensor(
        [(4 + 5 + 14 + 15) / 4, (4 + 5 + 0 + 15 + 10) / 5, (2 + 3 + 6 + 7 + 16 + 17) / 6], dtype=torch.bfloat16
    )
    torch.testing.assert_close(out.flatten(), expected)


def test_router_uses_bias_only_for_selection() -> None:
    moe = loop._MoE(
        dict(n_routed_experts=4, ep_comm_name="", num_experts_per_tok=2, routed_scaling_factor=2),
        torch.device("cpu"),
        1,
        2,
    )
    moe.gate = torch.tensor([[-1.0], [0.0], [1.0], [2.0]])
    moe.correction = torch.tensor([2.0, 0, 0, 0])
    indices, weights = moe._route(torch.ones(1, 1, dtype=torch.bfloat16))
    assert set(indices.flatten().tolist()) == {0, 3}
    values = moe.gate.flatten().sigmoid()[indices]
    torch.testing.assert_close(weights, 2 * values / values.sum())


@pytest.mark.skipif(current_platform.get_ascend_soc_generation() != "a5", reason="requires A5")
def test_a5_mxfp8_matmul_and_tp_norm() -> None:
    import torch_npu

    from xllm.python.kernels_npu.triton.rms_norm import tp_add_rms_norm

    x = torch.ones(16, 128, device="npu", dtype=torch.bfloat16)
    q, scales = dynamic_mx_quant(x, scale_alg=1)
    weight = torch.ones(128, 128, device="npu", dtype=torch.bfloat16)
    w, ws = dynamic_mx_quant(weight)
    y = quant_matmul_mx(q, w.T.contiguous(), ws.transpose(0, 1).contiguous(), scales)
    torch.testing.assert_close(y, x * 128)
    assert torch_npu.get_npu_format(format_cast_mxfp8_nz(w)) == 29
    residual = torch.randn(3, 6144, device="npu", dtype=torch.bfloat16)
    partials = torch.randn(8, 3, 6144, device="npu", dtype=torch.bfloat16)
    gamma = torch.ones_like(residual[0])
    norm, updated = tp_add_rms_norm(partials.flatten(0, 1), residual, gamma, 1e-6)
    expected = residual + partials.float().sum(0).bfloat16()
    torch.testing.assert_close(updated, expected, rtol=0, atol=0)
    torch.testing.assert_close(norm, torch.nn.functional.rms_norm(expected.float(), (6144,), eps=1e-6).bfloat16())

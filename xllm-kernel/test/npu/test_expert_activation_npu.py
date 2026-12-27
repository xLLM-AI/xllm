# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Check clipping, channel order and rounding at the expert projection boundary."""

import pytest
import torch
from xllm_kernel.ops.activation.npu import clipped_swiglu_with_bias, swiglu_w4a8


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_clipped_swiglu_applies_bias_to_the_up_half(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(371)
    value = (torch.randn(8, 256, generator=generator) * 5).to(dtype)
    gate, up = value.float().chunk(2, dim=-1)
    gate = gate.clamp_max(6.0)
    expected = gate * torch.sigmoid(gate * 1.702) * (up.clamp(-6.0, 6.0) + 1.0)
    actual = clipped_swiglu_with_bias(value.npu(), alpha=1.702, limit=6.0, bias=1.0)
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), rtol=0.018, atol=0.016)


def test_w4a8_graph_replays_new_values_with_bfloat16_rounding() -> None:
    generator = torch.Generator().manual_seed(372)
    source = torch.zeros(8, 256, device="npu", dtype=torch.float16)
    swiglu_w4a8(source, 2.0, graph_mode=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replayed = swiglu_w4a8(source, 2.0, graph_mode=True)

    for scale in (0.5, 5.0):
        value = (torch.randn(8, 256, generator=generator) * scale).half()
        gate, up = value.float().chunk(2, dim=-1)
        expected = (torch.nn.functional.silu(gate.clamp_max(2.0)) * up.clamp(-2.0, 2.0)).bfloat16()
        source.copy_(value)
        eager = swiglu_w4a8(source, 2.0, graph_mode=False)
        graph.replay()
        torch.npu.synchronize()
        for output in (eager, replayed):
            torch.testing.assert_close(output.cpu(), expected, rtol=0.009, atol=1e-4)

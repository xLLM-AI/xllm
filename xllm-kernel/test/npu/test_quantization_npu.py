# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Check static and dynamic NPU quantization storage and scale semantics."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch_npu
from xllm_kernel.ops.quantization import dynamic_quant, quantize_per_tensor


def test_static_qint8_quantization_uses_scale_and_zero_point() -> None:
    value = torch.tensor([[-4.0, -2.0, 0.0, 2.0, 4.0]], device="npu")
    scale = torch.full((1,), 2.0, device="npu")
    zero_point = torch.full((1,), 1, dtype=torch.int32, device="npu")
    actual = quantize_per_tensor(value, scale, zero_point, torch.qint8, -1)
    expected = torch.tensor([[-1, 0, 1, 2, 3]], dtype=torch.int8)
    torch.testing.assert_close(actual.cpu(), expected)


def test_static_int4_codes_are_packed_into_int32() -> None:
    value = torch.arange(-4, 4, dtype=torch.float16, device="npu").view(1, 8)
    scale = torch.ones((1,), dtype=value.dtype, device=value.device)
    zero_point = torch.zeros_like(scale)
    actual = quantize_per_tensor(value, scale, zero_point, torch.quint4x2, -1)
    expected = torch.tensor([[0x3210FEDC]], dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected)


def test_dynamic_quant_replays_new_scales() -> None:
    value = torch.tensor([[-8.0, 0.0, 8.0], [0.0, 16.0, -16.0]], dtype=torch.bfloat16, device="npu")
    dynamic_quant(value)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        quantized, scale = dynamic_quant(value)

    for multiplier in (2, -4):
        value.mul_(multiplier)
        graph.replay()
        source = value.cpu().float()
        expected_scale = source.abs().amax(dim=-1) / 127.0
        expected_codes = (source / expected_scale[:, None]).round().to(torch.int8)
        torch.testing.assert_close(scale.cpu(), expected_scale)
        torch.testing.assert_close(quantized.cpu(), expected_codes, rtol=0, atol=0)


def test_mxfp_expert_projections_on_meta_tensors(tmp_path: Path) -> None:
    if not hasattr(torch_npu, "float8_e8m0fnu") or not hasattr(torch_npu, "npu_swiglu_mx_quant"):
        pytest.skip("TorchNPU lacks the MXFP8 operator interfaces")
    # Simulate A5 discovery only in the child process. TorchNPU handles the
    # actual meta tensors, and the parent keeps its device-specific bindings.
    script = """
from unittest.mock import patch

import torch
import torch_npu
from xllm_kernel import current_platform, initialize
from xllm_kernel.ops.quantization import MXFP_OPERATIONS, grouped_matmul_mx, quant_matmul_mx, swiglu_mx_quant

with patch.object(current_platform, "get_ascend_soc_generation", return_value="a5"):
    initialize(device="npu", operations=tuple(op.contract.operation for op in MXFP_OPERATIONS))
with torch.device("meta"):
    x = torch.empty(8, 256, dtype=torch.bfloat16)
    groups = torch.empty(3, dtype=torch.int64)
    weight = torch.empty(3, 256, 256, dtype=torch.float8_e4m3fn).transpose(1, 2)
    scale = torch.empty(3, 256, 4, 2, dtype=torch.uint8).transpose(1, 2)
    gate_up = grouped_matmul_mx(x, weight, scale, groups)
    codes, scales = swiglu_mx_quant(gate_up)
    assert codes.shape == (8, 128) and codes.dtype == torch.float8_e4m3fn
    assert scales.shape == (8, 2, 2) and scales.dtype == torch.uint8
    down = torch.empty(3, 256, 128, dtype=codes.dtype).transpose(1, 2)
    down_scale = torch.empty(3, 256, 2, 2, dtype=scales.dtype).transpose(1, 2)
    routed = grouped_matmul_mx(codes, down, down_scale, groups, scales)
    shared = quant_matmul_mx(codes, down[0], down_scale[0], scales)
    for result in (routed, shared):
        assert result.shape == x.shape and result.dtype == x.dtype
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)

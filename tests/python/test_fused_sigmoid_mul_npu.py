# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Real-device coverage for output gating, view addressing and graph replay."""

from __future__ import annotations

import pytest
import torch

from xllm.python import kernels

pytestmark = pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU required")


def _case(
    tokens: int, heads: int, head_dim: int, dtype: torch.dtype, layout: str, device: str = "npu:0"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    width = heads * head_dim
    x_storage = torch.randn(tokens, width + 32, device=device, dtype=dtype)
    x = x_storage[:, 16 : width + 16]
    if layout == "contiguous":
        gate = torch.randn(tokens, width, device=device, dtype=dtype)
        return x, gate, x_storage, gate
    qkv = torch.randn(tokens, 2 * width + 2 * head_dim + 32, device=device, dtype=dtype)
    if layout == "interleaved":
        gate = qkv[:, 16 : 2 * width + 16].view(tokens, heads, 2 * head_dim)[:, :, head_dim:]
    else:
        gate = qkv[:, width + 16 : 2 * width + 16]
    return x, gate, x_storage, qkv


def _assert_close(actual: torch.Tensor, reference: torch.Tensor) -> None:
    tolerance = (1e-2, 2e-2) if actual.dtype == torch.bfloat16 else (2e-3, 2e-3)
    torch.testing.assert_close(actual, reference, rtol=tolerance[0], atol=tolerance[1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "tokens,heads,head_dim,layout",
    [
        (0, 4, 128, "interleaved"),
        (1, 12, 256, "grouped"),
        (3, 3, 33, "interleaved"),
        (65, 4, 1025, "grouped"),
        (129, 12, 256, "interleaved"),
        (1024, 8, 256, "contiguous"),
    ],
)
def test_values_strides_and_no_mutation(
    tokens: int, heads: int, head_dim: int, dtype: torch.dtype, layout: str
) -> None:
    torch.manual_seed(42)
    x, gate, x_storage, gate_storage = _case(tokens, heads, head_dim, dtype, layout)
    saved_x, saved_gate = x_storage.clone(), gate_storage.clone()
    reference = (x.float() * torch.sigmoid(gate.float().reshape_as(x))).to(dtype)
    output = kernels.fused_sigmoid_mul(x, gate)
    _assert_close(output, reference)
    assert output.is_contiguous()
    torch.testing.assert_close(x_storage, saved_x, rtol=0, atol=0)
    torch.testing.assert_close(gate_storage, saved_gate, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_reference_layout_and_dtype_paths(dtype: torch.dtype) -> None:
    x = torch.randn(3, 514, device="npu", dtype=dtype)[:, ::2]
    gate = torch.randn_like(x.T).T
    _assert_close(kernels.fused_sigmoid_mul(x, gate), x * torch.sigmoid(gate))


@pytest.mark.parametrize(("layout", "heads"), [("contiguous", 4), ("grouped", 12), ("interleaved", 12)])
def test_graph_replay_reads_new_inputs(layout: str, heads: int) -> None:
    x, gate, _, _ = _case(16, heads, 256, torch.bfloat16, layout)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            kernels.fused_sigmoid_mul(x, gate)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = kernels.fused_sigmoid_mul(x, gate)
    for step in range(5):
        x.fill_(step - 2)
        gate.fill_(step * 0.25 - 1)
        graph.replay()
        torch.npu.synchronize()
        _assert_close(result, x * torch.sigmoid(gate.reshape_as(x)))


def test_current_stream_and_device_guard() -> None:
    device = "npu:1" if torch.npu.device_count() > 1 else "npu:0"
    x, gate, _, _ = _case(7, 4, 256, torch.bfloat16, "interleaved", device)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        x.fill_(3)
        result = kernels.fused_sigmoid_mul(x, gate)
        reference = x * torch.sigmoid(gate.reshape_as(x))
    stream.synchronize()
    _assert_close(result, reference)


def test_operator_schema_alias_contract() -> None:
    x, gate, _, _ = _case(3, 4, 256, torch.bfloat16, "interleaved")
    torch.library.opcheck(
        torch.ops.xllm_python.fused_sigmoid_mul.default,
        (x, gate),
        test_utils=("test_schema",),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_saturation_and_nonfinite_values(dtype: torch.dtype) -> None:
    x = torch.tensor([[0, 1, -1, torch.inf, -torch.inf, torch.nan, -8, 8]], device="npu", dtype=dtype)
    gate = torch.tensor([[-torch.inf, torch.inf, torch.nan, 0, 0, 1, -100, 100]], device="npu", dtype=dtype)
    actual = kernels.fused_sigmoid_mul(x, gate)
    reference = x * torch.sigmoid(gate)
    torch.testing.assert_close(actual, reference, equal_nan=True)


def test_internal_storage_format_is_converted_to_nd() -> None:
    import torch_npu

    x = torch.randn(32, 256, device="npu", dtype=torch.float16)
    gate = torch.randn_like(x)
    x_nz = torch_npu.npu_format_cast(x, 29)
    gate_nz = torch_npu.npu_format_cast(gate, 29)
    _assert_close(kernels.fused_sigmoid_mul(x_nz, gate_nz), x * torch.sigmoid(gate))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_single_rounding_matches_fp32_reference(dtype: torch.dtype) -> None:
    x = torch.full((1, 1, 1), 3.0, device="npu", dtype=dtype)
    gate = torch.full_like(x, 0.3)
    expected = (x.float() * torch.sigmoid(gate.float())).to(dtype)
    actual = kernels.fused_sigmoid_mul(x, gate)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "input_shape,gate_shape,input_dtype,gate_dtype",
    [
        ((3,), (3,), torch.bfloat16, torch.bfloat16),
        ((2, 4), (2, 3), torch.bfloat16, torch.bfloat16),
        ((2, 0), (2, 0), torch.bfloat16, torch.bfloat16),
        ((2, 4), (2, 4), torch.int32, torch.int32),
        ((2, 4), (2, 4), torch.bfloat16, torch.float16),
    ],
)
def test_invalid_gate_is_rejected_before_launch(
    input_shape: tuple[int, ...],
    gate_shape: tuple[int, ...],
    input_dtype: torch.dtype,
    gate_dtype: torch.dtype,
) -> None:
    x = torch.zeros(input_shape, device="npu", dtype=input_dtype)
    gate = torch.zeros(gate_shape, device="npu", dtype=gate_dtype)
    with pytest.raises(RuntimeError):
        kernels.fused_sigmoid_mul(x, gate)


def test_mixed_devices_are_rejected_before_launch() -> None:
    x = torch.zeros(2, 4, device="npu", dtype=torch.bfloat16)
    gate = torch.zeros(2, 4, device="cpu", dtype=x.dtype)
    with pytest.raises(RuntimeError):
        kernels.fused_sigmoid_mul(x, gate)

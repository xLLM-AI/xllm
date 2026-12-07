# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""MindIE-SD Laser numerical, padding and ACLGraph coverage on idle NPUs."""

import os
from collections.abc import Callable
from importlib.util import find_spec

import pytest
import torch
import torch.nn.functional as F
from xllm_kernel.ops.attention.laser import OPERATION, laser_attention
from xllm_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_npu()
    or find_spec("mindiesd") is None
    or (os.environ.get("XLLM_KERNEL_OVERRIDE_LASER_ATTENTION") or "mindiesd")
    not in ("mindiesd", "npu.mindiesd.laser_attention"),
    reason="requires an NPU and mindiesd without an override selecting another backend",
)

_Attention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor]


@pytest.fixture(scope="module")
def mindiesd_attention() -> _Attention:
    assert OPERATION.get_prepared().spec.name == "npu.mindiesd.laser_attention"
    return laser_attention


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 2, 4097, 96), (2, 3, 4103, 128), (1, 7, 37732, 128), (1, 14, 37732, 128)])
def test_matches_fp32_attention_for_strided_and_h3_inputs(
    mindiesd_attention: _Attention,
    dtype: torch.dtype,
    shape: tuple[int, int, int, int],
    record_property: Callable[[str, object], None],
) -> None:
    batch, heads, sequence, width = shape
    generator = torch.Generator().manual_seed(6103)
    inputs = [
        torch.randn(batch, sequence, heads, width, dtype=dtype, generator=generator).transpose(1, 2) for _ in range(3)
    ]
    query, key, value = [tensor.to("npu") for tensor in inputs]
    assert not query.is_contiguous()
    scale = 0.13
    output = mindiesd_attention(query, key, value, scale)
    assert output.shape == query.shape and output.dtype == dtype
    assert output.data_ptr() not in (query.data_ptr(), key.data_ptr(), value.data_ptr())

    # Sampling queries keeps the independent FP32 oracle bounded for the
    # actual 37k-token geometry while retaining every key and value.
    indices = torch.linspace(0, sequence - 1, 17).long()
    expected = F.scaled_dot_product_attention(
        inputs[0].index_select(2, indices).float(), inputs[1].float(), inputs[2].float(), scale=scale
    )
    actual = output.index_select(2, indices.to(output.device)).cpu().float()
    error = actual - expected
    record_property("max_abs_error", error.abs().max().item())
    record_property("rms_error", error.square().mean().sqrt().item())
    tolerance = 2e-3 if dtype == torch.bfloat16 else 5e-4
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=tolerance)
    for tensor, original in zip((query, key, value), inputs, strict=True):
        torch.testing.assert_close(tensor.cpu(), original, rtol=0, atol=0)


def test_excludes_padding_and_ignores_sdk_environment_override(
    mindiesd_attention: _Attention, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "invalid_backend")
    query = torch.zeros(1, 2, 4097, 128, dtype=torch.bfloat16, device="npu")
    value = torch.full_like(query, 0.25)
    output = mindiesd_attention(query, query, value, 0.125)
    torch.testing.assert_close(output, value, rtol=0, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_preserves_large_qk_products_and_value_range(mindiesd_attention: _Attention, dtype: torch.dtype) -> None:
    query = torch.full((1, 2, 4097, 128), 32.0, dtype=dtype, device="npu")
    # Unscaled QK is 131072 while scaled logits fit FP16; BF16 V exceeds FP16.
    value = torch.full_like(query, 131072.0 if dtype == torch.bfloat16 else 16384.0)
    output = mindiesd_attention(query, query, value, 128**-0.5)
    torch.testing.assert_close(output, value, rtol=1e-2, atol=0)


def test_aclgraph_replay_reads_updated_values(mindiesd_attention: _Attention) -> None:
    query = torch.zeros(1, 2, 4097, 128, dtype=torch.bfloat16, device="npu")
    value = torch.full_like(query, 0.25)
    mindiesd_attention(query, query, value, 0.125)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = mindiesd_attention(query, query, value, 0.125)
    value.fill_(0.5)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output, value, rtol=0, atol=1e-3)

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Verify residual, quantization and concatenation contracts used by the model executor."""

import pytest
import torch
from xllm_kernel.ops.normalization import fused_add_rms_norm_dynamic_quant, fused_eh_norm, tp_add_rms_norm

_EPS = 1e-6


@pytest.mark.parametrize(("rows", "width"), [(3, 128), (16, 6144)])
def test_tp_add_rms_norm_accumulates_in_fp32(rows: int, width: int) -> None:
    generator = torch.Generator().manual_seed(163)
    partials = torch.randn(4, rows, width, generator=generator).bfloat16()
    residual = torch.randn(rows, width, generator=generator).bfloat16()
    weight = torch.rand(width, generator=generator).bfloat16()
    normalized, updated = tp_add_rms_norm(partials.flatten(0, 1).npu(), residual.npu(), weight.npu(), _EPS)

    expected = residual + partials.float().sum(0).bfloat16()
    torch.testing.assert_close(updated.cpu(), expected, atol=0, rtol=0)
    reference = torch.nn.functional.rms_norm(expected.float(), (width,), weight.float(), _EPS)
    torch.testing.assert_close(normalized.cpu(), reference.bfloat16(), atol=1e-2, rtol=1e-2)


def test_fused_eh_norm_preserves_projection_order() -> None:
    generator = torch.Generator().manual_seed(167)
    values = torch.randn(2, 5, 256, generator=generator).bfloat16()
    weights = torch.rand(2, 128, generator=generator).bfloat16()
    embed, carried = values.npu().chunk(2, dim=-1)
    actual = fused_eh_norm(embed, carried, *weights.npu().unbind(), _EPS)
    reference = [
        torch.nn.functional.rms_norm(value.float(), (128,), weight.float(), _EPS)
        for value, weight in zip(values.chunk(2, dim=-1), weights.unbind(), strict=True)
    ]
    torch.testing.assert_close(actual.cpu(), torch.cat(reference, dim=-1).bfloat16(), atol=1e-2, rtol=1e-2)


def test_fused_add_rms_norm_returns_per_token_scales_and_residual() -> None:
    generator = torch.Generator().manual_seed(173)
    value = torch.randn(7, 128, generator=generator).half()
    residual = torch.randn(value.shape, generator=generator).half()
    weight = torch.rand(128, generator=generator).half()
    codes, scales, updated = fused_add_rms_norm_dynamic_quant(value.npu(), residual.npu(), weight.npu(), _EPS)

    expected = value.float() + residual.float()
    normalized = torch.nn.functional.rms_norm(expected, (128,), weight.float(), _EPS)
    expected_scales = normalized.abs().amax(-1) / 127
    expected_codes = (normalized / expected_scales.unsqueeze(-1)).round().to(torch.int8)
    torch.testing.assert_close(updated.cpu(), expected.half(), atol=0, rtol=0)
    torch.testing.assert_close(scales.cpu(), expected_scales, atol=1e-6, rtol=5e-3)
    torch.testing.assert_close(codes.cpu(), expected_codes, atol=1, rtol=0)

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Validate Wan's full-width mixed-precision RMSNorm on the real NPU binding."""

import os

import pytest
import torch

from xllm.python.dit.parallel import ParallelRMSNorm, TensorParallel


def _identity(states: torch.Tensor) -> torch.Tensor:
    return states


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")
@pytest.mark.parametrize("tokens", [257, 512, 8190])
@pytest.mark.parametrize("magnitude", [0.0, 1e-4, 1.0, 256.0])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_wan_fused_rms_norm_preserves_weight_precision(
    tokens: int, magnitude: float, weight_dtype: torch.dtype
) -> None:
    from xllm_kernel.ops.normalization._wan_rms_norm_triton import wan_rms_norm

    generator = torch.Generator().manual_seed(42)
    states = (torch.randn(1, tokens, 5120, generator=generator) * magnitude).bfloat16()
    weight = torch.randn(5120, generator=generator).to(weight_dtype)
    expected = torch.nn.functional.rms_norm(states.float(), (5120,), weight.float(), 1e-6).bfloat16()
    group = TensorParallel(0, 1, _identity, _identity)
    base = torch.nn.RMSNorm(5120, eps=1e-6)
    norm = ParallelRMSNorm(base, group, rms_norm=wan_rms_norm)
    norm.load_state_dict({"weight": weight.npu()}, assign=True)
    reference = ParallelRMSNorm(base, group)
    reference.load_state_dict(norm.state_dict(), assign=True)
    device_states = states.npu()
    actual = norm(device_states).cpu()
    torch.testing.assert_close(actual, reference(device_states).cpu(), rtol=0, atol=0)
    assert actual.dtype == states.dtype
    assert norm.weight.dtype == weight_dtype
    assert set(norm.state_dict()) == {"weight"}
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-5)
    relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-30)
    assert relative_l2 < 5e-5


@pytest.mark.parametrize("size", [2, 4])
def test_local_rms_norm_rejects_sharded_hidden_dimension(size: int) -> None:
    group = TensorParallel(0, size, _identity, _identity)
    with pytest.raises(ValueError, match="TP=1"):
        ParallelRMSNorm(torch.nn.RMSNorm(5120, eps=1e-6), group, rms_norm=torch.nn.functional.rms_norm)

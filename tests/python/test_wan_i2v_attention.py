# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise Wan Q/K normalization, rotary embedding and attention on an idle NPU."""

import os
from collections.abc import Callable
from typing import Any

import pytest
import torch
from diffusers.models.transformers.transformer_wan import WanAttention
from torch.nn import functional as F

from xllm.python.dit.models.transformers.wan_i2v import _attention, _WanAttentionProcessor
from xllm.python.dit.parallel import ParallelRMSNorm, SequenceParallel, TensorParallel

pytestmark = pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")


@pytest.fixture
def mindiesd_laser(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable, list[tuple[int, ...]]]:
    mindiesd = pytest.importorskip("mindiesd")
    from mindiesd.layers import _custom_ops

    calls: list[tuple[int, ...]] = []
    native = _custom_ops.laser_attention

    def track_laser(query: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        calls.append(tuple(query.shape))
        return native(query, *args, **kwargs)

    monkeypatch.setattr(_custom_ops, "laser_attention", track_laser)

    # The shared Python test policy omits opt-in Laser. Use the real SDK here;
    # service tests exercise the worker's prepared xllm-kernel backend.
    def laser(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        return mindiesd.attention_forward(
            query,
            key,
            value,
            scale=scale,
            head_first=True,
            opt_mode="manual",
            op_type="ascend_laser_attention",
            layout="BNSD",
            use_env_override=False,
        )

    return laser, calls


@pytest.mark.parametrize(
    ("tokens", "padding", "dtype"),
    [
        (63, 0, torch.bfloat16),
        (63, 4041, torch.bfloat16),
        (4096, 0, torch.bfloat16),
        (4099, 5, torch.bfloat16),
        (4099, 0, torch.float16),
    ],
)
def test_laser_attention_excludes_sp_padding(
    mindiesd_laser: tuple[Callable, list[tuple[int, ...]]], tokens: int, padding: int, dtype: torch.dtype
) -> None:
    laser, calls = mindiesd_laser
    generator = torch.Generator().manual_seed(31)
    inputs = [torch.randn(1, tokens, 2, 128, generator=generator).to(dtype) for _ in range(3)]
    expected = F.scaled_dot_product_attention(*(tensor.transpose(1, 2).float() for tensor in inputs)).transpose(1, 2)
    # Nonzero padded keys/values make accidental inclusion observable.
    padded = [F.pad(tensor, (0, 0, 0, 0, 0, padding), value=20).npu() for tensor in inputs]
    with torch.no_grad():
        actual = _attention(*padded, tokens, laser=laser).cpu()
    assert actual.shape == (1, tokens + padding, 2, 128)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual[:, :tokens].float(), expected, atol=0.003, rtol=0.02)
    assert actual[:, tokens:].count_nonzero() == 0
    assert len(calls) == int(tokens >= 4000)


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
    return tensor


@pytest.mark.parametrize(
    ("tokens", "weight_dtype", "eps"),
    [(257, torch.bfloat16, 1e-6), (512, torch.float32, 1e-5), (8190, torch.float32, 1e-6)],
)
def test_wan_qk_rms_norm_matches_eager(tokens: int, weight_dtype: torch.dtype, eps: float) -> None:
    from xllm_kernel.ops.normalization._triton.wan_rms_norm import supports_wan_rms_norm_5120, wan_rms_norm_5120

    if not supports_wan_rms_norm_5120(torch.device("npu", 0)):
        pytest.skip("Wan 5120-wide RMSNorm requires Ascend 910B with CANN 9.3")

    generator = torch.Generator().manual_seed(42)
    states = torch.randn(1, tokens, 5120, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(5120, generator=generator, dtype=weight_dtype)
    # Adding the last square first moves column 2048 across a BF16 midpoint.
    states[0, 0].zero_()
    states[0, 0, ::2048] = torch.tensor([5, 31, 4480], dtype=states.dtype)
    weight[2048] = 1
    states[0, -1].mul_(1e-3)  # Make the tail row sensitive to epsilon.
    states, weight = states.npu(), weight.npu()
    tp = TensorParallel(0, 1, _identity, _identity)
    reference = ParallelRMSNorm(torch.nn.RMSNorm(5120, eps=eps), tp)
    reference.load_state_dict({"weight": weight}, assign=True)
    expected = reference(states)

    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    actual = wan_rms_norm_5120(states, weight, eps)
    peak = torch.npu.max_memory_allocated() - before
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # A materialized plane of FP32 squares would exceed this bound.
    assert peak < states.numel() * 4


def test_processor_fused_rotary_matches_fp32_path() -> None:
    from xllm_kernel.ops.positional_encoding._triton.wan_rotary_mul import wan_rotary_mul

    torch.manual_seed(42)
    sp = SequenceParallel(0, 1, _identity, _exchange)
    attention = WanAttention(dim=256, heads=2, dim_head=128).to(device="npu:0", dtype=torch.bfloat16)
    reference = _WanAttentionProcessor(sp)
    fused = _WanAttentionProcessor(sp, rotary=wan_rotary_mul)
    reference.live_rows = fused.live_rows = 17
    states = torch.randn(1, 20, 256, dtype=torch.bfloat16, device="npu:0")
    angles = torch.randn(1, 20, 1, 64, device="npu:0").repeat_interleave(2, dim=-1)
    rotary = angles.cos(), angles.sin()
    with torch.no_grad():
        expected = reference(attention, states, rotary_emb=rotary)
        actual = fused(attention, states, rotary_emb=rotary)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("with_rotary", [False, True])
def test_sp_overlap_matches_synchronous_wan_attention(with_rotary: bool) -> None:
    torch.manual_seed(42)
    attn = WanAttention(dim=256, heads=2, dim_head=128, added_kv_proj_dim=256).to(device="npu:0", dtype=torch.bfloat16)
    states = torch.randn(1, 20, 256, dtype=torch.bfloat16, device="npu:0")
    context = torch.randn(1, 769, 256, dtype=torch.bfloat16, device="npu:0")
    angles = torch.randn(1, 20, 1, 64, device="npu:0").repeat_interleave(2, dim=-1)
    rotary = (angles.cos(), angles.sin()) if with_rotary else None
    pending = False
    completed = 0

    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        # Exercise both SP layouts locally, including padding on the gathered sequence.
        scatter, gather = (2, 1) if scatter_heads else (1, 2)
        return torch.cat(tensor.chunk(2, dim=scatter), dim=gather)

    def async_exchange(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        nonlocal pending
        assert not pending, "Only one SP send buffer may be in flight"
        pending = True
        result = exchange(tensor, scatter_heads)

        def wait() -> torch.Tensor:
            nonlocal pending, completed
            pending = False
            completed += 1
            return result

        return wait

    reference = _WanAttentionProcessor(SequenceParallel(0, 2, _identity, exchange))
    overlap = _WanAttentionProcessor(SequenceParallel(0, 2, _identity, exchange, async_exchange))
    reference.live_rows = overlap.live_rows = 39
    with torch.no_grad():
        attn.set_processor(reference)
        expected = attn(states, rotary_emb=rotary)
        expected_cross = attn(states, context)
        attn.set_processor(overlap)
        torch.testing.assert_close(attn(states, rotary_emb=rotary), expected, atol=0, rtol=0)
        assert completed == 2 and not pending
        torch.testing.assert_close(attn(states, context), expected_cross, atol=0, rtol=0)
        assert completed == 2 and not pending


def test_processor_uses_laser_only_for_self_attention(
    mindiesd_laser: tuple[Callable, list[tuple[int, ...]]],
) -> None:
    laser, calls = mindiesd_laser
    torch.manual_seed(31)
    sp = SequenceParallel(0, 1, _identity, _exchange)
    attn = WanAttention(dim=128, heads=1, dim_head=128, added_kv_proj_dim=128).to(device="npu:0", dtype=torch.bfloat16)
    dense_processor = _WanAttentionProcessor(sp)
    laser_processor = _WanAttentionProcessor(sp, laser)
    dense_processor.live_rows = laser_processor.live_rows = 4099
    states = torch.randn(1, 4104, 128, device="npu:0", dtype=torch.bfloat16)
    context = torch.randn(1, 769, 128, device="npu:0", dtype=torch.bfloat16)
    with torch.no_grad():
        expected_self = dense_processor(attn, states)
        actual_self = laser_processor(attn, states)
        torch.testing.assert_close(actual_self, expected_self, atol=0.004, rtol=0.02)
        assert len(calls) == 1
        expected_cross = dense_processor(attn, states, context)
        actual_cross = laser_processor(attn, states, context)
        torch.testing.assert_close(actual_cross, expected_cross, atol=0, rtol=0)
        assert len(calls) == 1

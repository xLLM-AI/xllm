# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise Wan Q/K normalization, rotary embedding and attention on an idle NPU."""

import os
from collections.abc import Callable
from functools import partial
from importlib.util import find_spec
from typing import Any
from unittest.mock import patch

import pytest
import torch
from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
from torch.nn import functional as F

from xllm_omni.python.dit.models.transformers.wan_i2v import _attention, _WanAttentionProcessor
from xllm_omni.python.dit.parallel import ParallelRMSNorm, SequenceParallel, TensorParallel, W8A8ParallelLinear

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


def _check_wan_laser(_: int) -> None:
    from xllm_kernel.ops.attention import laser as laser_ops
    from xllm_kernel.runtime import prepare_operation

    from xllm_omni.python.dit import configure_mindiesd_ops

    configure_mindiesd_ops()
    operation = laser_ops.OPERATION
    kernel = prepare_operation(operation.contract.operation, "npu", "eager", operation.implementations[0])

    device = torch.device("npu:0")
    laser = laser_ops.wan_laser_attention(device)
    from xllm_kernel.ops.attention.laser import mindiesd
    from xllm_kernel.ops.attention.laser.triton import _pack as pack_module

    assert laser is mindiesd.packed_laser_attention

    # Exercise the actual dispatch without allocating a video-sized tensor.
    def meta_input(tokens: int, heads: int = 5) -> torch.Tensor:
        return torch.empty(1, tokens, heads, 128, dtype=torch.bfloat16, device="meta").transpose(1, 2)

    with (
        patch.object(pack_module, "_pack", side_effect=AssertionError),
        patch.object(mindiesd, "laser_attention") as standard,
    ):
        for tokens, heads in ((4095, 5), (219601, 10), (4096, 8)):
            tensor = meta_input(tokens, heads)
            assert laser(tensor, tensor, tensor, 128**-0.5) is standard.return_value
        query = meta_input(4096)
        longer = meta_input(4097)
        assert laser(query, longer, longer, 128**-0.5) is standard.return_value

    generator = torch.Generator().manual_seed(31)
    with torch.inference_mode():
        for tokens, heads in ((4096, 5), (4097, 10), (4351, 5)):
            inputs = [torch.randn(1, tokens, heads, 128, generator=generator).bfloat16().npu() for _ in range(3)]
            expected = _attention(*inputs, laser=kernel.function)
            with patch.object(pack_module, "_pack", wraps=pack_module._pack) as pack:
                actual = _attention(*inputs, laser=laser)
            assert pack.call_count == 3
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    tensor = inputs[0].transpose(1, 2)
    short = tensor[:, :, :2048]
    half = tensor.half()
    with torch.inference_mode(), patch.object(pack_module, "_pack", side_effect=AssertionError):
        for inputs in ((short,) * 3, (half,) * 3, (tensor, tensor, tensor.contiguous())):
            expected = kernel.function(*inputs, scale=128**-0.5)
            actual = laser(*inputs, scale=128**-0.5)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_wan_laser_packing() -> None:
    pytest.importorskip("mindiesd")
    from xllm_kernel.ops.attention.laser import supports_wan_laser_packing

    if not supports_wan_laser_packing(torch.device("npu:0")):
        pytest.skip("requires Wan LASER packing support")
    # The shared test runtime freezes the registry without the opt-in LASER backend.
    torch.multiprocessing.spawn(_check_wan_laser, nprocs=1)


def _check_wan_rainfusion(_: int) -> None:
    from xllm_kernel.ops.attention.rainfusion import WAN_RAINFUSION_OPERATION
    from xllm_kernel.runtime import prepare_operation

    from xllm_omni.python.dit import configure_mindiesd_ops

    configure_mindiesd_ops()
    kernel = prepare_operation(
        WAN_RAINFUSION_OPERATION.contract.operation, "npu", "eager", WAN_RAINFUSION_OPERATION.implementations[0]
    )

    torch.manual_seed(31)
    # Large matching Q/K vectors make each token select itself. Any misplaced
    # boundary tokens are visible directly in the output's random V values.
    for sparse_type, grid in (
        ("rf_v3", (32, 30, 52)),
        ("rf_v3", (32, 45, 80)),
        ("rf_v3", (5, 29, 37)),
        ("rf_v2", (5, 29, 37)),
    ):
        frames, height, width = grid
        tokens = frames * height * width
        padding = (-tokens) % 4
        query = torch.randn(1, tokens, 2, 128, device="npu:0", dtype=torch.bfloat16) * 6
        value = torch.randn_like(query)
        padded = [F.pad(tensor, (0, 0, 0, 0, 0, padding), value=20) for tensor in (query, query, value)]
        sparse = partial(kernel.function, grid=grid, sparse_type=sparse_type, sparsity=0.8)
        actual = _attention(*padded, tokens, rainfusion=sparse)
        torch.testing.assert_close(actual[:, :tokens], value, rtol=0, atol=0)
        assert actual[:, tokens:].count_nonzero() == 0

    # Only the protected first frame can attend to the low-scoring second half.
    query = torch.zeros(1, 4096, 2, 128, device="npu:0", dtype=torch.bfloat16)
    query[..., 0] = 1
    key = query.clone()
    key[:, 2048:] *= -1
    value = torch.zeros_like(query)
    value[:, 2048:] = 1
    sparse = partial(kernel.function, grid=(8, 16, 32), sparse_type="rf_v3", sparsity=0.8)
    actual = _attention(query, key, value, rainfusion=sparse)
    assert (actual[:, :512] > 0).all()
    assert actual[:, 512:].count_nonzero() == 0

    # Compare the grouped SP round trip against the unsplit kernel, including
    # the last padded row and distinct values for every destination head.
    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        scatter, gather = (2, 1) if scatter_heads else (1, 2)
        return torch.cat(tensor.chunk(4, dim=scatter), dim=gather)

    def async_exchange(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        result = exchange(tensor, scatter_heads)
        return lambda: result

    processor = _WanAttentionProcessor(SequenceParallel(0, 4, _identity, exchange, async_exchange))
    processor.live_rows = 5 * 29 * 37
    processor.rainfusion = partial(kernel.function, grid=(5, 29, 37), sparse_type="rf_v3", sparsity=0.8)
    value = torch.randn(1, 1342, 40, 128, device="npu:0", dtype=torch.bfloat16)
    query = torch.randn_like(exchange(value, True)) * 6
    expected = _attention(query, query, exchange(value, True), processor.live_rows, rainfusion=processor.rainfusion)
    actual = processor._overlap_rainfusion(query, query, value, async_exchange)
    torch.testing.assert_close(actual, exchange(expected, False), atol=0, rtol=0)


def test_wan_rainfusion_sp_padding_and_spatial_order() -> None:
    if find_spec("mindiesd") is None:
        pytest.skip("requires MindIE-SD")
    # The shared test worker has already frozen its default kernel policy.
    torch.multiprocessing.spawn(_check_wan_rainfusion, nprocs=1)


def _identity(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
    return tensor


@torch.no_grad()
def test_wan_sp8_rainfusion_head_order() -> None:
    from xllm_kernel.ops.positional_encoding._triton.wan_rotary_mul import wan_rotary_mul

    torch.manual_seed(56)
    attn = WanAttention(dim=128, heads=40, dim_head=128).to(device="npu:0", dtype=torch.bfloat16)
    states = torch.randn(1, 17, 128, device="npu:0", dtype=torch.bfloat16)
    angles = torch.randn(1, 17, 1, 64, device="npu:0").repeat_interleave(2, dim=-1)
    rotary = angles.cos(), angles.sin()
    sent: list[torch.Tensor] = []

    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        if scatter_heads:
            sent.append(tensor.reshape(1, 17, 40, 128).clone())
            return torch.cat(tensor.chunk(8, dim=2), dim=1)
        return torch.cat(tensor.chunk(8, dim=1), dim=2)

    def async_exchange(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        result = exchange(tensor, scatter_heads)
        return lambda: result

    def sparse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        assert q.size(1) == 135
        return q * k + v

    sp = SequenceParallel(0, 8, _identity, exchange, async_exchange)
    processor = _WanAttentionProcessor(sp, rotary=partial(wan_rotary_mul, sp_size=8))
    processor.rainfusion = sparse
    processor.live_rows = 135  # One padded row in the simulated 8 x 17 token exchange.
    expected = processor(attn, states, rotary_emb=rotary)
    original = sent.copy()
    sent.clear()
    processor.head_swap = (14, 34)
    actual = processor(attn, states, rotary_emb=rotary)
    order = torch.arange(40)
    order[[14, 34]] = order[[34, 14]]
    assert len(sent) == 3
    for before, after in zip(original, sent, strict=True):
        torch.testing.assert_close(after.cpu(), before.cpu()[:, :, order], atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
def test_wan22_text_only_cross_attention() -> None:
    torch.manual_seed(42)
    attention = WanAttention(
        dim=256, heads=2, dim_head=128, is_cross_attention=True, processor=WanAttnProcessor()
    ).eval()
    states = torch.randn(1, 17, 256)
    text = torch.randn(1, 512, 256)
    expected = attention(states, text)
    attention = attention.to(device="npu:0", dtype=torch.bfloat16)
    attention.set_processor(_WanAttentionProcessor(SequenceParallel(0, 1, _identity, _exchange)))
    actual = attention(states.to(attention.to_q.weight), text.to(attention.to_q.weight))
    torch.testing.assert_close(actual.float().cpu(), expected, atol=0.004, rtol=0.02)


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
@pytest.mark.parametrize("projections", [(), ("to_q", "to_k"), ("to_q", "to_k", "to_v")])
def test_sp_overlap_matches_synchronous_wan_attention(with_rotary: bool, projections: tuple[str, ...]) -> None:
    from xllm_kernel.ops.positional_encoding._triton.wan_rotary_mul import wan_rotary_mul

    from xllm.python.kernels_npu import quantization

    torch.manual_seed(42)
    attn = WanAttention(dim=512, heads=4, dim_head=128, added_kv_proj_dim=512).to(device="npu:0", dtype=torch.bfloat16)
    tp = TensorParallel(0, 1, _identity, _identity)
    for name in projections:
        base = getattr(attn, name)
        layer = W8A8ParallelLinear(base, tp, use_transposed_weight=True)
        layer.weight = torch.nn.Parameter(layer.prepare_weight(base.weight.detach()), requires_grad=False)
        layer.bias = base.bias
        setattr(attn, name, layer)
    shared = len(projections) == 3
    states = torch.randn(1, 20, 512, dtype=torch.bfloat16, device="npu:0")
    context = torch.randn(1, 769, 512, dtype=torch.bfloat16, device="npu:0")
    angles = torch.randn(1, 20, 1, 64, device="npu:0").repeat_interleave(2, dim=-1)
    rotary = (angles.cos(), angles.sin()) if with_rotary else None
    pending = False
    completed = 0
    exchanges: list[bool] = []

    def exchange(tensor: torch.Tensor, scatter_heads: bool) -> torch.Tensor:
        assert not pending, "Only one SP send buffer may be in flight"
        exchanges.append(scatter_heads)
        # Exercise both SP layouts locally, including padding on the gathered sequence.
        scatter, gather = (2, 1) if scatter_heads else (1, 2)
        return torch.cat(tensor.chunk(2, dim=scatter), dim=gather)

    def async_exchange(tensor: torch.Tensor, scatter_heads: bool) -> Callable[[], torch.Tensor]:
        nonlocal pending
        result = exchange(tensor, scatter_heads)
        pending = True

        def wait() -> torch.Tensor:
            nonlocal pending, completed
            pending = False
            completed += 1
            return result

        return wait

    reference = _WanAttentionProcessor(SequenceParallel(0, 2, _identity, exchange), quantized_qkv=shared)
    overlap = _WanAttentionProcessor(
        SequenceParallel(0, 2, _identity, exchange, async_exchange),
        rotary=partial(wan_rotary_mul, sp_size=2),
        quantized_qkv=shared,
    )
    reference.live_rows = overlap.live_rows = 39

    def run(processor: _WanAttentionProcessor) -> tuple[torch.Tensor, torch.Tensor]:
        attn.set_processor(processor)
        with patch.object(quantization, "dynamic_quant", wraps=quantization.dynamic_quant) as quant:
            output = attn(states, rotary_emb=rotary)
            assert quant.call_count == (1 if shared else len(projections))
            assert exchanges == [True, True, True, False] and not pending
            exchanges.clear()
            quant.reset_mock()
            cross = attn(states, context)
            assert quant.call_count == len(projections)
            assert not exchanges
        return output, cross

    with torch.no_grad():
        expected = run(reference)
        if with_rotary:
            synchronous = _WanAttentionProcessor(
                SequenceParallel(0, 2, _identity, exchange),
                rotary=partial(wan_rotary_mul, sp_size=2),
                quantized_qkv=shared,
            )
            synchronous.live_rows = reference.live_rows
            torch.testing.assert_close(run(synchronous), expected, atol=0, rtol=0)
        torch.testing.assert_close(run(overlap), expected, atol=0, rtol=0)
        assert completed == 2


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

# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Check the runtime-compiled kernels against independent CPU tensor operations."""

import pytest
import torch
from xllm_kernel.ops.attention import dsv41


def _rotate(x, cos, sin):
    tail = x[..., -64:].float().unflatten(-1, (32, 2))
    real, imag = tail.unbind(-1)
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2)
    return torch.cat((x[..., :-64], rotated.to(x.dtype)), dim=-1)


def _rope_inputs(rows):
    angles = torch.linspace(-2.8, 3.1, rows * 32).reshape(rows, 32)
    cos, sin = angles.cos(), angles.sin()
    expanded = cos.repeat_interleave(2, dim=-1)
    signed = torch.stack((-sin, sin), dim=-1).flatten(-2)
    offsets = ((torch.arange(8 * 64, dtype=torch.int32) ^ 1) * 4).npu()
    return cos, sin, (expanded.npu(), signed.npu(), offsets)


@pytest.mark.parametrize(("dim", "heads"), [(128, 1), (128, 8), (512, 1), (512, 8)])
def test_partial_rope_variants(dim, heads):
    value = torch.randn((7, heads, dim), generator=torch.Generator().manual_seed(41)).bfloat16()
    cos, sin, inputs = _rope_inputs(value.size(0))
    expected = _rotate(value, cos[:, None], -sin[:, None])
    result = value.npu()
    dsv41.v41_partial_rope_(result, *inputs, True)
    torch.testing.assert_close(result.cpu(), expected, atol=0.016, rtol=0.008)


def test_swa_rope_updates_only_valid_cache_rows():
    value = torch.randn((3, 512), generator=torch.Generator().manual_seed(42)).bfloat16()
    cos, sin, inputs = _rope_inputs(value.size(0))
    expected = _rotate(value, cos, sin)
    cache = torch.full((7, 512), -8, dtype=torch.bfloat16)
    result, cache_device = value.npu(), cache.npu()
    dsv41.v41_swa_rope_cache_(result, *inputs, torch.tensor([3, -1, 5], dtype=torch.int32).npu(), cache_device)
    cache[[3, 5]] = expected[[0, 2]]
    torch.testing.assert_close(result.cpu(), expected, atol=0.016, rtol=0.008)
    torch.testing.assert_close(cache_device.cpu(), cache, atol=0.016, rtol=0.008)


def test_index_key_transform_and_query_quantization():
    rng = torch.Generator().manual_seed(43)
    value = torch.randn((13, 128), generator=rng).bfloat16()
    weight = torch.randn((128,), generator=rng).bfloat16()
    cos, sin, _ = _rope_inputs(value.size(0))
    normalized = (value.float() * value.float().square().mean(-1, keepdim=True).add(1e-6).rsqrt() * weight).bfloat16()
    result = dsv41.v41_index_key_transform(value.npu(), weight.npu(), torch.cat((cos, sin), dim=-1).npu(), 1e-6)
    torch.testing.assert_close(result.cpu(), _rotate(normalized, cos, sin), atol=0.032, rtol=0.01)

    query = torch.randn((17, 32, 128), generator=rng).bfloat16()
    query[0] = 0
    scale = (query.float().abs().amax(dim=-1) / 127).half().clamp_min(2**-24)
    expected = (query.float() / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    codes, actual_scale = dsv41.v41_index_query_quant(query.npu())
    torch.testing.assert_close(actual_scale.cpu(), scale, atol=0, rtol=0)
    torch.testing.assert_close(codes.cpu(), expected, atol=1, rtol=0)
    assert not codes[0].cpu().any()


def test_c2_decode_uses_cache_and_previous_batch_rows():
    rng = torch.Generator().manual_seed(44)
    kv, scores, state, state_scores = [torch.randn((5, 512), generator=rng) for _ in range(4)]
    weight = torch.randn((512,), generator=rng).bfloat16()
    previous = torch.tensor([2, -1, 4, -2, 0], dtype=torch.int32)
    from_batch = previous[:, None] < 0
    batch_indices, state_indices = (-previous - 1).clamp_min(0), previous.clamp_min(0)
    left = torch.where(from_batch, kv[batch_indices], state[state_indices])
    left_scores = torch.where(from_batch, scores[batch_indices], state_scores[state_indices])
    members, gates = torch.stack((left, kv), dim=1), torch.stack((left_scores, scores), dim=1)
    pooled = (members * gates.softmax(dim=1)).sum(dim=1).bfloat16().float()
    expected = (pooled * pooled.square().mean(-1, keepdim=True).add(1e-6).rsqrt() * weight).bfloat16()
    prefill = dsv41.v41_c2_pool_norm(members.npu(), gates.npu(), weight.npu(), 1e-6)
    decode = dsv41.v41_c2_decode_pool_norm(
        kv.npu(), scores.npu(), state.npu(), state_scores.npu(), previous.npu(), weight.npu(), 1e-6
    )
    torch.testing.assert_close(prefill.cpu(), expected, atol=0.032, rtol=0.012)
    torch.testing.assert_close(decode.cpu(), prefill.cpu(), atol=0, rtol=0)


def test_index_query_replays_with_new_values_on_capture_stream(monkeypatch) -> None:
    from xllm_kernel.ops.attention.dsv41.tilelang import prepare_v41_kernels

    prepare_v41_kernels()
    # A fresh worker inherits disabled backend autoload and reopens the cached kernels.
    prepare_v41_kernels.cache_clear()
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    prepare_v41_kernels()
    query = torch.zeros((3, 32, 128), dtype=torch.bfloat16, device="npu")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        codes, scales = dsv41.v41_index_query_quant(query)

    for value in (127.0, -254.0):
        query.fill_(value)
        graph.replay()
        assert torch.all(codes.cpu() == (127 if value > 0 else -127))
        assert torch.all(scales.cpu() == abs(value) / 127)

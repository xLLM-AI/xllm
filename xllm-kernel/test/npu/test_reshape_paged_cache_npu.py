# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Paged KV writes through the startup-selected NPU provider."""

import pytest
import torch
import torch_npu
from xllm_kernel.ops.kv_cache import reshape_paged_cache
from xllm_kernel.platform import current_platform


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "graph"])
@torch.inference_mode()
def test_paged_cache_writes_selected_slots(dtype: torch.dtype, graph_mode: bool) -> None:
    is_a5 = current_platform.get_ascend_soc_generation() == "a5"
    heads, head_dim = (3, 17) if is_a5 else (2, 128)
    blocks, page_size = 4, 128
    capacity = blocks * page_size
    generator = torch.Generator().manual_seed(2911)
    key = torch.randn((5, heads, head_dim), dtype=dtype, generator=generator)
    value = torch.randn((5, heads, head_dim), dtype=dtype, generator=generator)
    key_npu, value_npu = key.npu(), value.npu()
    expected_key = torch.full((blocks, page_size, heads, head_dim), -2, dtype=dtype)
    expected_value = torch.full_like(expected_key, 3)
    key_cache, value_cache = expected_key.npu(), expected_value.npu()
    slots = torch.full((key.size(0),), -1, dtype=torch.int32).npu()
    key_pointer, value_pointer = key_cache.data_ptr(), value_cache.data_ptr()

    def write() -> torch.Tensor:
        return reshape_paged_cache(slots, key_npu, value_npu, key_cache, value_cache)

    assert write() is key_cache
    torch.npu.synchronize()
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            assert write() is key_cache

    for step, mapping in enumerate(((page_size - 1, -1, page_size, 0, capacity - 1), (2, 257, -1, 311, 3))):
        host_slots = torch.tensor(mapping, dtype=torch.int32)
        slots.copy_(host_slots)
        key_rows = key + step
        value_rows = value - step
        key_npu.copy_(key_rows)
        value_npu.copy_(value_rows)
        if graph_mode:
            graph.replay()
        else:
            assert write() is key_cache

        valid = host_slots >= 0
        offsets = host_slots[valid].long()
        expected_key.flatten(0, 1).index_copy_(0, offsets, key_rows[valid])
        expected_value.flatten(0, 1).index_copy_(0, offsets, value_rows[valid])
        assert key_cache.data_ptr() == key_pointer
        assert value_cache.data_ptr() == value_pointer
        torch.testing.assert_close(key_cache.cpu(), expected_key, atol=0, rtol=0)
        torch.testing.assert_close(value_cache.cpu(), expected_value, atol=0, rtol=0)


@pytest.mark.parametrize("layout", ["nd", "nz", "shared"])
@torch.inference_mode()
def test_paged_cache_token_strides(layout: str, request: pytest.FixtureRequest) -> None:
    if current_platform.get_ascend_soc_generation() == "a5":
        pytest.skip("Ascend950 requires contiguous KV")
    blocks, page_size, tokens = 26, 128, 3073
    source = torch.randn((tokens, 1, 640), dtype=torch.bfloat16, device="npu")
    _, key, value = source.split((64, 512, 64), dim=-1)
    if layout == "nz":
        previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") in ("enable", b"enable")
        request.addfinalizer(lambda: setattr(torch.npu.config, "allow_internal_format", previous))
        torch.npu.config.allow_internal_format = True

    def make_cache(width: int) -> torch.Tensor:
        if layout == "nz":
            cache = torch_npu.empty_with_format(
                (blocks, width // 16, page_size, 16), dtype=source.dtype, device="npu", acl_format=29
            )
            assert torch_npu.get_npu_format(cache) == torch_npu.Format.FRACTAL_NZ
            return torch_npu.copy_memory_(cache, torch.zeros(cache.shape, dtype=cache.dtype, device="npu"))
        return torch.zeros((blocks, page_size, 1, width), dtype=source.dtype, device="npu")

    key_cache = make_cache(key.size(-1))
    if layout == "shared":
        value, value_cache = key, key_cache
    else:
        value_cache = make_cache(value.size(-1))
    slots = torch.full((tokens,), -1, dtype=torch.int32, device="npu")
    reshape_paged_cache(slots, key, value, key_cache, value_cache)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        reshape_paged_cache(slots, key, value, key_cache, value_cache)

    source.add_(1)
    mapping = torch.arange(tokens, dtype=torch.int32) + page_size - 1
    mapping[1::31] = -1
    slots.copy_(mapping)
    graph.replay()
    valid = mapping >= 0
    for rows, cache in ((key, key_cache), (value, value_cache)):
        expected = torch.zeros((blocks, page_size, 1, rows.size(-1)), dtype=cache.dtype)
        expected.flatten(0, 1).index_copy_(0, mapping[valid].long(), rows.cpu()[valid])
        if layout == "nz":
            expected = expected.view(blocks, page_size, -1, 16).transpose(1, 2)
            cache = torch_npu.copy_memory_(torch.empty(cache.shape, dtype=cache.dtype, device="npu"), cache)
        torch.testing.assert_close(cache.cpu(), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_paged_cache_rejects_invalid_layouts_before_writing() -> None:
    if current_platform.get_ascend_soc_generation() == "a5":
        pytest.skip("requires the A2/A3 cache provider")
    key = torch.ones((2, 1, 128), dtype=torch.bfloat16, device="npu")
    value = torch.ones((2, 1, 256), dtype=key.dtype, device="npu")[..., ::2]
    slots = torch.arange(2, dtype=torch.int32, device="npu")
    caches = torch.zeros((2, 1, 128, 1, 128), dtype=key.dtype, device="npu")
    with pytest.raises(RuntimeError, match="packed heads and features"):
        reshape_paged_cache(slots, key, value, caches[0], caches[1])
    with pytest.raises(RuntimeError, match="shared cache"):
        reshape_paged_cache(slots, key, torch.zeros_like(key), caches[0], caches[0])
    assert not caches.cpu().count_nonzero()


@torch.inference_mode()
def test_paged_cache_ignores_out_of_range_slots() -> None:
    shape = (2, 128, 1, 64)
    cache = torch.full(shape, 7, dtype=torch.bfloat16).npu()
    rows = torch.zeros((3, *shape[-2:]), dtype=cache.dtype).npu()
    slots = torch.tensor([shape[0] * shape[1], -1, 0], dtype=torch.int32).npu()

    assert reshape_paged_cache(slots, rows, rows, cache, cache) is cache
    expected = torch.full(shape, 7, dtype=cache.dtype)
    expected[0, 0].zero_()
    torch.testing.assert_close(cache.cpu(), expected, atol=0, rtol=0)

# SPDX-License-Identifier: MIT
"""Exercise real mapped Host block transfers and caller-owned stream dependencies."""

import pytest
import torch
from xllm_kernel.ops.kv_cache import fabric_block_copy as fabric
from xllm_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    current_platform.get_ascend_soc_generation() not in ("a2", "a3"), reason="requires Ascend A2/A3"
)


def create(
    output,
    host_bytes,
    block_bytes,
    max_pairs,
    numa_node=-1,
    *,
    slots_per_direction=1,
    chunk_bytes=32768,
    **host_options,
):
    host_pool = fabric.FabricHostPool(
        device=output.device.index,
        block_bytes=block_bytes,
        block_num=host_bytes // block_bytes,
        numa_node=numa_node,
        **host_options,
    )
    device_pool = fabric.FabricDevicePool(output, block_bytes=block_bytes)
    return fabric.FabricBlockTransfer(
        host_pool=host_pool,
        device_pool=device_pool,
        max_pairs=max_pairs,
        slots_per_direction=slots_per_direction,
        chunk_bytes=chunk_bytes,
    )


@pytest.mark.parametrize(
    "block_bytes,count,chunk_bytes",
    [
        (32, 3, 32768),
        (81952, 67, 16384),
        (81952, 67, 81920),
        (81920, 2000, 32768),
    ],
)
def test_noncontiguous_blocks(block_bytes, count, chunk_bytes):
    source_blocks = count * 2 + 7
    destination_blocks = count * 2 + 9
    output = torch.full((destination_blocks, block_bytes), 0xA7, dtype=torch.uint8, device="npu")
    context = create(output, source_blocks * block_bytes, block_bytes, count, chunk_bytes=chunk_bytes)
    host = context.host_pool.tensor.view(-1).view(source_blocks, block_bytes)
    generator = torch.Generator().manual_seed(1978)
    host.copy_(torch.randint(0, 256, host.shape, dtype=torch.uint8, generator=generator))
    sources = torch.randperm(source_blocks, generator=generator)[:count]
    destinations = torch.randperm(destination_blocks, generator=generator)[:count]
    context.set_h2d_pairs(torch.stack((sources, destinations), dim=1))
    context.submit_h2d(stream=torch.npu.current_stream())
    torch.npu.synchronize()
    expected = torch.full((destination_blocks, block_bytes), 0xA7, dtype=torch.uint8)
    expected[destinations] = host[sources]
    assert torch.equal(output.cpu(), expected)
    del host
    context.close()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_device_pool_borrows_existing_tensor_storage(dtype):
    block_bytes = 96
    item_bytes = torch.empty((), dtype=dtype).element_size()
    backing = torch.zeros((6, block_bytes // item_bytes), dtype=dtype, device="npu")
    existing = backing[1:5]  # Contiguous view with a nonzero storage offset.
    device_pool = fabric.FabricDevicePool(existing, block_bytes=block_bytes)
    assert device_pool.tensor.data_ptr() == existing.data_ptr()
    assert device_pool.block_num == 4
    del existing, backing  # The pool owns a reference to the original storage.
    host_pool = fabric.FabricHostPool(device=device_pool.device, block_bytes=block_bytes, block_num=7)
    host_pool.tensor.copy_(torch.arange(7 * block_bytes).to(torch.uint8).view(7, block_bytes))
    expected_host = host_pool.tensor.clone()
    expected_device = torch.zeros((4, block_bytes), dtype=torch.uint8)
    expected_device[2] = expected_host[6]
    expected_host[0] = expected_host[6]
    transfer = fabric.FabricBlockTransfer(host_pool=host_pool, device_pool=device_pool)
    transfer.set_h2d_pairs(torch.tensor([[6, 2]], dtype=torch.int64))
    transfer.set_d2h_pairs(torch.tensor([[2, 0]], dtype=torch.int64))
    transfer.submit_h2d(stream=torch.npu.current_stream())
    transfer.submit_d2h(stream=torch.npu.current_stream())
    torch.npu.synchronize()
    assert torch.equal(device_pool.tensor.cpu(), expected_device)
    assert torch.equal(host_pool.tensor, expected_host)
    transfer.close()
    host_pool.close()


def test_rejected_plan_preserves_previous_publication():
    output = torch.zeros((8, 32), dtype=torch.uint8, device="npu")
    context = create(output, 8 * 32, 32, 4)
    host = context.host_pool.tensor.view(-1).view(8, 32)
    host[6].fill_(0x5A)
    context.set_h2d_pairs(torch.tensor([[6, 2]], dtype=torch.int64))
    for invalid in (
        torch.tensor([[-1, 0]]),
        torch.tensor([[0, 8]]),
        torch.tensor([[0, 1], [1, 1]]),
        torch.zeros((5, 2), dtype=torch.int64),
    ):
        with pytest.raises(RuntimeError):
            context.set_h2d_pairs(invalid)
    context.submit_h2d(stream=torch.npu.current_stream())
    torch.npu.synchronize()
    expected = torch.zeros((8, 32), dtype=torch.uint8)
    expected[2].fill_(0x5A)
    assert torch.equal(output.cpu(), expected)
    del host
    context.close()


@pytest.mark.parametrize(
    "block_bytes,count,chunk_bytes",
    [
        (32, 3, 32768),
        (81952, 67, 16384),
        (81952, 67, 81920),
        (81920, 2000, 32768),
    ],
)
def test_d2h_noncontiguous_blocks(block_bytes, count, chunk_bytes):
    source_blocks = count * 2 + 7
    destination_blocks = count * 2 + 9
    generator = torch.Generator().manual_seed(1978)
    source_cpu = torch.randint(0, 256, (source_blocks, block_bytes), dtype=torch.uint8, generator=generator)
    source = source_cpu.npu()
    context = create(source, destination_blocks * block_bytes, block_bytes, count, chunk_bytes=chunk_bytes)
    host = context.host_pool.tensor.view(-1).view(destination_blocks, block_bytes)
    host.fill_(0xA7)
    sources = torch.randperm(source_blocks, generator=generator)[:count]
    destinations = torch.randperm(destination_blocks, generator=generator)[:count]
    context.set_d2h_pairs(torch.stack((sources, destinations), dim=1))
    context.submit_d2h(stream=torch.npu.current_stream())
    torch.npu.synchronize()
    expected = torch.full(host.shape, 0xA7, dtype=torch.uint8)
    expected[destinations] = source_cpu[sources]
    assert torch.equal(host, expected)
    assert torch.equal(source.cpu(), source_cpu)
    del host
    context.close()


def test_rejected_d2h_plan_preserves_both_directions():
    device = torch.full((8, 32), 0xA7, dtype=torch.uint8, device="npu")
    context = create(device, 16 * 32, 32, 4)
    host = context.host_pool.tensor.view(-1).view(16, 32)
    host.fill_(0x31)
    host[12].fill_(0x5A)
    context.set_h2d_pairs(torch.tensor([[12, 2]], dtype=torch.int64))
    # Host destination 14 exceeds the HBM block count, but is valid for D2H.
    context.set_d2h_pairs(torch.tensor([[2, 14]], dtype=torch.int64))
    for invalid in (
        torch.tensor([[-1, 0]]),
        torch.tensor([[8, 0]]),
        torch.tensor([[0, 16]]),
        torch.tensor([[0, 1], [1, 1]]),
        torch.zeros((5, 2), dtype=torch.int64),
    ):
        with pytest.raises(RuntimeError):
            context.set_d2h_pairs(invalid)
    with pytest.raises(RuntimeError, match="slot index"):
        context.set_d2h_pairs(torch.tensor([[0, 0]]), slot=1)
    with pytest.raises(RuntimeError, match="slot index"):
        context.submit_d2h(stream=torch.npu.current_stream(), slot=1)
    context.submit_h2d(stream=torch.npu.current_stream())
    context.submit_d2h(stream=torch.npu.current_stream())
    torch.npu.synchronize()
    expected = torch.full(host.shape, 0x31, dtype=torch.uint8)
    expected[12].fill_(0x5A)
    expected[14].fill_(0x5A)
    assert torch.equal(host, expected)
    del host
    context.close()


def test_layer_queue_with_per_kernel_finished_events():
    layers = 32
    batches = 2
    slots = layers * batches
    block_bytes = 32
    device = torch.zeros((slots, block_bytes), dtype=torch.uint8, device="npu")
    context = create(device, slots * 2 * block_bytes, block_bytes, 1, -1, slots_per_direction=slots)
    host = context.host_pool.tensor.view(-1).view(slots * 2, block_bytes)
    host.fill_(0xA7)
    for slot in range(slots):
        host[slot].fill_(slot)
        context.set_h2d_pairs(torch.tensor([[slot, slot]], dtype=torch.int64), slot=slot)
        context.set_d2h_pairs(torch.tensor([[slot, slots + slot]], dtype=torch.int64), slot=slot)
    expected = host.clone()
    expected[slots:] = expected[:slots] + 1
    h2d_stream = torch.npu.Stream()
    compute_stream = torch.npu.Stream()
    d2h_stream = torch.npu.Stream()
    ready = [torch.npu.Event() for _ in range(slots)]
    computed = [torch.npu.Event() for _ in range(slots)]
    finished = [torch.npu.Event() for _ in range(slots)]
    # All H2D kernels are submitted before layer execution starts. Each slot
    # remains immutable until the corresponding stream event completes.
    h2d_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(h2d_stream):
        for slot in range(slots):
            context.submit_h2d(stream=torch.npu.current_stream(), slot=slot)
            ready[slot].record()
    with torch.npu.stream(compute_stream):
        for slot in range(slots):
            compute_stream.wait_event(ready[slot])
            device[slot].add_(1)
            computed[slot].record()
    with torch.npu.stream(d2h_stream):
        for slot in range(slots):
            d2h_stream.wait_event(computed[slot])
            context.submit_d2h(stream=torch.npu.current_stream(), slot=slot)
            finished[slot].record()
    # Waiting only for the final D2H event includes the preceding stream work.
    finished[-1].synchronize()
    assert torch.equal(host, expected)
    assert torch.equal(device.cpu(), expected[slots:])
    del host
    context.close()

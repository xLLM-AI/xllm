# SPDX-License-Identifier: MIT
"""Real multi-rank checks for the fused sharded H2D plus AllGather operator.

Every rank verifies its own complete Fabric output, including destination blocks
that must remain untouched. Sessions bind their own Host mappings and block
views while reusing the module's symmetric signal workspace.
"""
import os
import time

import pytest
import torch
import torch.distributed as dist
from xllm_kernel.ops.kv_cache.fabric_h2d import FabricBlockTransfer, FabricDevicePool, FabricHostPool
from xllm_kernel.ops.kv_cache.fabric_h2d_allgather import FabricGroupH2DAllGather

import fabric_allgather_support as support

SENTINEL = 0xA7

# The operator needs one process per rank, so a plain single-device pytest run
# must not collect these cases: run them under
# `torchrun --nproc-per-node=16 -m pytest xllm-kernel/test/npu/test_fabric_h2d_allgather_npu.py`.
pytestmark = pytest.mark.skipif(
    not 2 <= int(os.environ.get("WORLD_SIZE", "0")) <= 16,
    reason="requires a 2..16-process torchrun launch")


@pytest.fixture(scope="module")
def resources():
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    assert 2 <= dist.get_world_size() <= 16
    # Keep an older transfer allocation alive before the collective reserves VA.
    host_pool = FabricHostPool(device=torch.npu.current_device(),
                                  block_bytes=32, block_num=4)
    workspace = support.make_signal_workspace(support.fresh_init_method())
    output = torch.empty(support.OUTPUT_BYTES, dtype=torch.uint8, device="npu")
    yield workspace, output
    host_pool.close()
    support.close_signal_workspace(workspace)
    dist.destroy_process_group()


@pytest.fixture
def sessions(resources):
    workspace, output = resources
    created = []

    def factory(**kwargs):
        session = support.Session(workspace, output, **kwargs)
        created.append(session)
        return session

    yield factory
    for session in reversed(created):
        session.close()


def payload(blocks, block_bytes, seed=1978):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (blocks, block_bytes), dtype=torch.uint8,
                         generator=generator)


def expected(host_data, pairs, output_blocks, block_bytes, fill=SENTINEL):
    result = torch.full((output_blocks, block_bytes), fill, dtype=torch.uint8)
    if pairs.numel():
        result[pairs[:, 1]] = host_data[pairs[:, 0]]
    return result


def run_and_check(session, pairs, host_data, *, plan=0, chunk_bytes=32768,
                  fill=SENTINEL):
    session.transfer.output.fill_(fill)
    session.publish(pairs, plan=plan)
    session.copy(plan=plan, chunk_bytes=chunk_bytes)
    blocks = session.transfer.output.shape[0]
    reference = expected(host_data, pairs, blocks, session.block_bytes, fill)
    actual = session.transfer.output.cpu()
    assert torch.equal(actual, reference), f"rank {session.rank} output mismatch"


def test_random_noncontiguous_blocks(sessions):
    session = sessions(block_bytes=81920, host_blocks=2100, output_blocks=2100)
    host_data = payload(2100, 81920)
    generator = torch.Generator().manual_seed(1978)
    sources = torch.randperm(2100, generator=generator)[:2000]
    destinations = torch.randperm(2100, generator=generator)[:2000]
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    run_and_check(session, torch.stack((sources, destinations), dim=1), host_data)


def test_count_boundaries(sessions):
    session = sessions(block_bytes=1024, host_blocks=160, output_blocks=160)
    host_data = payload(160, 1024)
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    for count in (0, 1, 3, 15, 16, 17, 33, 127):
        generator = torch.Generator().manual_seed(1978 + count)
        sources = torch.randperm(160, generator=generator)[:count]
        destinations = torch.randperm(160, generator=generator)[:count]
        run_and_check(session, torch.stack((sources, destinations), dim=1), host_data)


def test_repeated_source_blocks(sessions):
    session = sessions(block_bytes=64, host_blocks=16, output_blocks=256)
    host_data = payload(16, 64, seed=5)
    generator = torch.Generator().manual_seed(5)
    sources = torch.arange(200) % 7
    destinations = torch.randperm(256, generator=generator)[:200]
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    run_and_check(session, torch.stack((sources, destinations), dim=1), host_data)


@pytest.mark.parametrize("block_bytes,count,chunk_bytes", [
    (81952, 67, 32768),
    (81952, 67, 81920),
    (32, 2000, 32768),
    (81920, 2000, 16384),
])
def test_block_tails_and_chunk_sizes(sessions, block_bytes, count, chunk_bytes):
    host_blocks = count * 2 + 7
    output_blocks = count * 2 + 9
    session = sessions(block_bytes=block_bytes, host_blocks=host_blocks,
                       output_blocks=output_blocks)
    host_data = payload(host_blocks, block_bytes)
    generator = torch.Generator().manual_seed(1978)
    sources = torch.randperm(host_blocks, generator=generator)[:count]
    destinations = torch.randperm(output_blocks, generator=generator)[:count]
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    run_and_check(session, torch.stack((sources, destinations), dim=1), host_data,
                  chunk_bytes=chunk_bytes)


def test_rejected_publications_preserve_previous_plan(sessions):
    session = sessions(block_bytes=32, host_blocks=16, output_blocks=16, max_pairs=8)
    host_data = torch.zeros((16, 32), dtype=torch.uint8)
    host_data[6].fill_(0x5A)
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    session.publish(torch.tensor([[6, 2]], dtype=torch.int64))
    capacity = session.transfer.output.shape[0]
    if session.rank == 0:
        for invalid in (torch.tensor([[-1, 0]], dtype=torch.int64),
                        torch.tensor([[16, 0]], dtype=torch.int64),
                        torch.tensor([[0, capacity]], dtype=torch.int64),
                        torch.tensor([[0, 1], [1, 1]], dtype=torch.int64),
                        torch.zeros((9, 2), dtype=torch.int64)):
            with pytest.raises(RuntimeError):
                session.transfer.write_plan(invalid)
        with pytest.raises(RuntimeError, match="plan index"):
            session.transfer.write_plan(torch.tensor([[0, 0]], dtype=torch.int64), plan=1)
    session.transfer.output.fill_(SENTINEL)
    session.copy()
    reference = expected(host_data, torch.tensor([[6, 2]], dtype=torch.int64),
                         session.transfer.output.shape[0], 32)
    assert torch.equal(session.transfer.output.cpu(), reference)


def test_capacity_boundary_16384_pairs(sessions):
    count = 16384
    session = sessions(block_bytes=32, host_blocks=count, output_blocks=count,
                       max_pairs=count)
    host_data = payload(count, 32)
    generator = torch.Generator().manual_seed(1978)
    sources = torch.randperm(count, generator=generator)
    destinations = torch.randperm(count, generator=generator)
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    run_and_check(session, torch.stack((sources, destinations), dim=1), host_data)
    if session.rank == 0:
        oversized = torch.zeros((count + 1, 2), dtype=torch.int64)
        with pytest.raises(RuntimeError, match="control capacity"):
            session.transfer.write_plan(oversized)
    with pytest.raises(RuntimeError, match="max_pairs per plan must be in 1..16384"):
        torch.classes.xllm_kernel.FabricGroupH2DAllGatherContext(
            session.workspace, session.device_pool._context, 32,
            count + 1, -1, 2 * 1024 * 1024, 1, session.rank, session.world)


def test_source_offset_above_four_gib(sessions):
    block_bytes = 32
    far_block = (2 ** 32) // block_bytes
    host_blocks = far_block + 2
    session = sessions(block_bytes=block_bytes, host_blocks=host_blocks,
                       output_blocks=8, max_pairs=2)
    far = torch.full((block_bytes,), 0xD5, dtype=torch.uint8)
    near = torch.full((block_bytes,), 0x31, dtype=torch.uint8)
    if session.rank == 0:
        session.host[far_block].copy_(far)
        session.host[0].copy_(near)
    dist.barrier()
    session.transfer.output.fill_(SENTINEL)
    session.publish(torch.tensor([[far_block, 3], [0, 1]], dtype=torch.int64))
    session.copy()
    reference = torch.full((session.transfer.output.shape[0], block_bytes), SENTINEL,
                           dtype=torch.uint8)
    reference[3] = far
    reference[1] = near
    assert torch.equal(session.transfer.output.cpu(), reference)


def test_changed_graph_replay(sessions):
    session = sessions(block_bytes=81920, host_blocks=32, output_blocks=24,
                       plan_slots=2)
    host_data = torch.arange(32, dtype=torch.uint8)[:, None].expand(32, 81920).contiguous()
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    first = torch.tensor([[1, 3], [5, 8], [9, 12]], dtype=torch.int64)
    session.publish(first)
    capture_stream = torch.npu.Stream()
    capture_stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=capture_stream):
        session.transfer.copy(plan=0)
    session.transfer.output.fill_(SENTINEL)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(session.transfer.output.cpu(),
                       expected(host_data, first, session.transfer.output.shape[0],
                                81920))
    second = torch.tensor([[30, 0], [22, 7]], dtype=torch.int64)
    host_data[30].fill_(0xC5)
    if session.rank == 0:
        session.host[30].fill_(0xC5)
        session.transfer.write_plan(second)
    dist.barrier()
    # The first replay's blocks are not restored by the operator, so re-sentinel
    # the region before checking that the changed plan lands in its own blocks.
    session.transfer.output.fill_(SENTINEL)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(session.transfer.output.cpu(),
                       expected(host_data, second, session.transfer.output.shape[0],
                                81920))
    session.publish(torch.empty((0, 2), dtype=torch.int64))
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(session.transfer.output.cpu(),
                       expected(host_data, second, session.transfer.output.shape[0],
                                81920))
    graph.reset()


def test_repeated_calls_advance_generations(sessions):
    session = sessions(block_bytes=1024, host_blocks=32, output_blocks=16)
    host_data = payload(32, 1024, seed=11)
    generator = torch.Generator().manual_seed(11)
    sources = torch.randperm(32, generator=generator)[:8]
    destinations = torch.randperm(16, generator=generator)[:8]
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    pairs = torch.stack((sources, destinations), dim=1)
    for _ in range(20):
        run_and_check(session, pairs, host_data)


def test_queued_plans_and_consumer_dependencies(sessions):
    session = sessions(block_bytes=1024, host_blocks=32, output_blocks=8,
                       plan_slots=4)
    host_data = payload(32, 1024, seed=21)
    if session.rank == 0:
        session.host.copy_(host_data)
    dist.barrier()
    plans = [torch.tensor([[index, index]], dtype=torch.int64) for index in range(4)]
    session.transfer.output.fill_(SENTINEL)
    session.publish(plans[0], plan=0)
    session.publish(plans[1], plan=1)
    session.publish(plans[2], plan=2)
    session.publish(plans[3], plan=3)
    transfer_stream = torch.npu.Stream()
    compute_stream = torch.npu.Stream()
    ready = [torch.npu.Event() for _ in range(4)]
    transfer_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(transfer_stream):
        for plan in range(4):
            session.transfer.copy(plan=plan)
            ready[plan].record()
    with torch.npu.stream(compute_stream):
        for plan in range(4):
            compute_stream.wait_event(ready[plan])
            session.transfer.output[plan].add_(1)
    compute_stream.synchronize()
    torch.npu.synchronize()
    expected_output = torch.full((session.transfer.output.shape[0], 1024), SENTINEL,
                                 dtype=torch.uint8)
    for plan in range(4):
        expected_output[plan] = host_data[plan]
        expected_output[plan].add_(1)
    assert torch.equal(session.transfer.output.cpu(), expected_output)


def test_non_owner_cannot_publish(sessions):
    session = sessions(block_bytes=1024, host_blocks=4, output_blocks=4)
    if session.rank != 0:
        with pytest.raises(RuntimeError, match="only the Host payload owner"):
            session.transfer.write_plan(torch.tensor([[0, 0]], dtype=torch.int64))
        with pytest.raises(RuntimeError, match="only the Host payload owner"):
            _ = session.transfer.host


@pytest.mark.parametrize("count", [0, 1, 17])
def test_queued_empty_and_sparse_graph_calls(sessions, count):
    session = sessions(block_bytes=1024, host_blocks=32, output_blocks=32,
                       max_pairs=32)
    host_data = payload(32, 1024, seed=41)
    if session.rank == 0:
        session.host.copy_(host_data)
    ids = torch.arange(count, dtype=torch.int64)
    pairs = torch.stack((ids, ids), dim=1)
    session.publish(pairs)
    output = session.transfer.output[:32]
    output.fill_(SENTINEL)
    consumer = torch.empty(1024 * 1024, dtype=torch.uint8, device="npu")
    capture_stream = torch.npu.Stream()
    capture_stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=capture_stream):
        for call in range(64):
            session.transfer.copy()
            # Uneven downstream work makes ranks enter the next call at
            # different times, including when there is no payload to send.
            if session.rank == (call // 4) % session.world:
                consumer.fill_(call)
    torch.npu.synchronize()
    dist.barrier()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    assert torch.equal(output.cpu(), expected(host_data, pairs, 32, 1024))
    graph.reset()


@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "0")) < 3,
                    reason="requires a producer, an observer and a late peer")
def test_payload_waits_for_all_rank_entries(sessions):
    session = sessions(block_bytes=1024, host_blocks=4, output_blocks=4,
                       max_pairs=1)
    host_data = payload(4, 1024, seed=41)
    if session.rank == 0:
        session.host.copy_(host_data)
    pairs = torch.tensor([[1, 2]], dtype=torch.int64)
    session.publish(pairs)
    output = session.transfer.output[:4]
    output.fill_(SENTINEL)
    snapshot_stream = torch.npu.Stream()
    torch.npu.synchronize()
    dist.barrier()

    # One pair belongs to the last rank, whose first peer is rank 0. Hold its
    # penultimate peer outside the call so per-peer permission alone would let
    # it overwrite rank 0 before the complete group has entered.
    late_rank = session.world - 2
    if session.rank != late_rank:
        session.transfer.copy()
    dist.barrier()
    observation = [None]
    if session.rank == 0:
        # The last lane owns the only pair. Channel 0 follows the per-lane
        # epochs; each (source, lane) signal holds eight INT32 values.
        lanes = session.transfer.memory_info()["lanes"]
        arrived = [(lanes + peer * lanes + lanes - 1) * 8
                   for peer in range(1, session.world)
                   if peer != late_rank]
        ready = False
        deadline = time.monotonic() + 5
        # Independent-stream D2H observes progress while the collective stream
        # waits for the late rank; it must not wait on that blocked stream.
        with torch.npu.stream(snapshot_stream):
            while time.monotonic() < deadline:
                signals = session.workspace.view(torch.int32).cpu()
                if bool(signals[arrived].eq(1).all()):
                    ready = True
                    break
                time.sleep(0.001)
            time.sleep(0.05)
            before_entry = output.cpu()
        observation[0] = dict(
            peers_ready=ready,
            output_unchanged=bool(before_entry.eq(SENTINEL).all()),
            destination_already_copied=torch.equal(before_entry[2], host_data[1]))

    # Release the late rank and finish every device operation before asserting,
    # so a failed entry check cannot leave peers blocked in the collective.
    dist.barrier()
    if session.rank == late_rank:
        session.transfer.copy()
    torch.npu.synchronize()
    dist.barrier()
    assert torch.equal(output.cpu(), expected(host_data, pairs, 4, 1024))
    dist.broadcast_object_list(observation, src=0)
    assert observation[0]["peers_ready"], "early ranks did not reach kernel entry"
    assert observation[0]["output_unchanged"], (
        f"payload reached rank 0 before rank {late_rank} entered: {observation[0]}")


def test_workspace_initialization_finishes_on_caller_stream(sessions):
    session = sessions(block_bytes=32, host_blocks=4, output_blocks=4)
    scratch = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device="npu")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for value in range(16):
            scratch.fill_(value)
        session.workspace.fill_(0xA7)
        session.transfer.initialize_workspace()
        assert stream.query(), "initialization returned before its stream completed"
    assert torch.count_nonzero(session.workspace.cpu()).item() == 0
    dist.barrier()
    host_data = payload(4, 32)
    if session.rank == 0:
        session.host.copy_(host_data)
    run_and_check(session, torch.tensor([[1, 2]], dtype=torch.int64), host_data)


def test_block_transfer_and_collective_share_address_window(resources):
    _, output_region = resources
    host_pool = FabricHostPool(device=torch.npu.current_device(),
                                  block_bytes=32, block_num=4)
    device = torch.zeros((4, 32), dtype=torch.uint8, device="npu")
    transfer = FabricBlockTransfer(
        host_pool=host_pool, device_pool=FabricDevicePool(device, block_bytes=32),
        max_pairs=1)
    host_data = payload(4, 32)
    host_pool.tensor.copy_(host_data)
    transfer.set_h2d_pairs(torch.tensor([[1, 2]], dtype=torch.int64))
    transfer.submit_h2d(torch.npu.current_stream())
    reference = torch.zeros((4, 32), dtype=torch.uint8)
    reference[2] = host_data[1]
    assert torch.equal(device.cpu(), reference)
    output_region[:32].copy_(device[2])
    assert torch.equal(output_region[:32].cpu(), host_data[1])
    transfer.close()
    host_pool.close()


def test_output_view_keeps_its_allocation_device(resources):
    _, output_region = resources
    device = torch.npu.current_device()
    other = (dist.get_rank() + 1) % dist.get_world_size()
    with torch.npu.device(other):
        local = FabricDevicePool(output_region, block_bytes=32).tensor.flatten()
        assert local.device == torch.device(f"npu:{device}")
        assert torch.npu.current_device() == other
    local[:32].fill_(0x5A)
    assert torch.equal(local[:32].cpu(), torch.full((32,), 0x5A, dtype=torch.uint8))


def test_peer_tensor_view_retains_storage_and_rank_offsets(resources):
    workspace, _ = resources
    rank, world = dist.get_rank(), dist.get_world_size()
    # Each peer has a different view offset. The pool must register the entire
    # allocator segment and write only the selected tensor's byte range.
    backing = torch.full((world + 10, 48), 0, dtype=torch.bfloat16, device="npu")
    existing = backing[rank + 1:rank + 9]
    pool = FabricDevicePool(existing, block_bytes=96)
    assert pool.tensor.data_ptr() == existing.data_ptr()
    guard = backing.view(torch.uint8).clone()
    del existing
    support.attach_device_pool(pool)
    transfer = FabricGroupH2DAllGather(
        workspace, pool, host_bytes=4 * 96, max_pairs=1,
        rank=rank, world_size=world)
    transfer.initialize_workspace()
    support.attach_host(transfer)
    if rank == 0:
        transfer.host.fill_(0x35)
        transfer.write_plan(torch.tensor([[1, 2]], dtype=torch.int64))
    dist.barrier()
    transfer.copy()
    torch.npu.synchronize()
    reference = guard.cpu()
    reference[rank + 3].fill_(0x35)
    assert torch.equal(backing.view(torch.uint8).cpu(), reference)
    del backing, guard
    # The caller's tensor may disappear while the pool and captured consumers
    # retain its storage. Closing registration keeps the local tensor valid.
    support.close_host(transfer)
    support.close_device_pool(pool)
    expected = torch.zeros((8, 96), dtype=torch.uint8)
    expected[2].fill_(0x35)
    assert torch.equal(pool.tensor.cpu(), expected)


@pytest.mark.parametrize("block_bytes", [4_000_000_032, 2**32 - 32])
def test_block_bytes_above_four_gb_rejected(resources, block_bytes):
    _, output = resources
    with pytest.raises(RuntimeError, match="at most 4 GB"):
        FabricDevicePool(output, block_bytes=block_bytes)

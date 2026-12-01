# SPDX-License-Identifier: MIT
"""Shared 16-rank setup: signal workspace, peer HBM output and Host payload."""
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist

from xllm_kernel.ops.kv_cache.fabric_h2d_allgather import (
    FabricGroupH2DAllGather, host_pid)
from xllm_kernel.ops.kv_cache.fabric_h2d import FabricDevicePool

SHARE_DESCRIPTOR_BYTES = 152
# Only the two signal channels and per-lane epochs live in symmetric memory.
WORKSPACE_BYTES = 1024 * 1024
# One shared peer output region for the whole test module; 384 MiB covers the
# largest case (4009 blocks of 81,952 bytes) and stays inside free HBM.
OUTPUT_BYTES = 384 * 1024**2


def make_signal_workspace(init_method):
    """Use the public ACLSHMEM Python API; no payload goes through this heap."""
    import shmem

    attributes = shmem.InitAttr()
    attributes.my_rank = dist.get_rank()
    attributes.n_ranks = dist.get_world_size()
    attributes.ip_port = init_method
    attributes.local_mem_size = 64 * 1024**2
    attributes.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
    assert shmem.set_conf_store_tls(False, "") == 0
    assert shmem.aclshmem_init(attributes) == 0
    return shmem.aclshmem_create_tensor([WORKSPACE_BYTES], torch.uint8, torch.npu.current_device())


def close_signal_workspace(workspace):
    import shmem

    dist.barrier()
    shmem.aclshmem_free_tensor(workspace)
    assert shmem.aclshmem_finalize() == 0


def fresh_init_method():
    """Rank 0 picks an unused local rendezvous endpoint for ACLSHMEM."""
    import socket
    endpoint = None
    if dist.get_rank() == 0:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            endpoint = f"tcp://127.0.0.1:{listener.getsockname()[1]}"
    values = [endpoint]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def gathered_host_pids(world):
    """Collect every rank's Host PID, required for import authorization."""
    pid = host_pid()
    pids = [torch.empty_like(pid) for _ in range(world)]
    dist.all_gather(pids, pid)
    return torch.stack(pids).reshape(-1).to(torch.int32).contiguous()


def attach_device_pool(pool):
    """Register caller-owned output and map every peer's existing storage."""
    world, rank = dist.get_world_size(), dist.get_rank()
    descriptor = pool.descriptor()
    descriptors = [None] * world
    dist.all_gather_object(descriptors, descriptor)
    dist.barrier()
    pool.attach(descriptors, rank=rank)
    dist.barrier()


def close_device_pool(pool):
    dist.barrier()
    pool.close()
    dist.barrier()


def attach_host(transfer):
    """Broadcast rank 0's Host share, authorize every Host PID, then attach."""
    world, rank = transfer.world_size, transfer.rank
    descriptor = (transfer.host_export() if rank == 0 else
                  torch.empty(SHARE_DESCRIPTOR_BYTES, dtype=torch.uint8))
    dist.broadcast(descriptor, src=0)
    pids = gathered_host_pids(world)
    if rank == 0:
        transfer.host_authorize(pids)
    dist.barrier()
    transfer.attach_host(descriptor)
    dist.barrier()


def close_host(transfer):
    """Release this rank's Host payload mapping."""
    dist.barrier()
    transfer.close()
    dist.barrier()


class Session:
    """One shared Host payload and one operator context on the module resources.

    Sessions run one at a time and reuse caller-owned output storage and the
    signal workspace. Each session registers its block view outside capture.
    """

    def __init__(self, workspace, output, *, block_bytes, host_blocks, output_blocks,
                 max_pairs=16384, plan_slots=1, numa_node=-1,
                 page_bytes=2 * 1024 * 1024):
        self.block_bytes = block_bytes
        self.host_blocks = host_blocks
        self.output_blocks = output_blocks
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        capacity = output.numel() // block_bytes
        if capacity < output_blocks:
            raise RuntimeError("the peer output region is smaller than requested")
        self.device_pool = FabricDevicePool(
            output[:output_blocks * block_bytes], block_bytes=block_bytes)
        attach_device_pool(self.device_pool)
        self.transfer = FabricGroupH2DAllGather(
            workspace, self.device_pool, host_bytes=host_blocks * block_bytes,
            max_pairs=max_pairs, plan_slots=plan_slots,
            numa_node=numa_node, page_bytes=page_bytes, rank=self.rank,
            world_size=self.world)
        self.workspace = workspace.narrow(0, 0, self.transfer.memory_info()["control_bytes"])
        self.transfer.initialize_workspace()
        attach_host(self.transfer)
        self.host = (self.transfer.host.view(host_blocks, block_bytes)
                     if self.rank == 0 else None)

    def publish(self, pairs, plan=0):
        if self.rank == 0:
            self.transfer.write_plan(pairs, plan=plan)
        dist.barrier()

    def copy(self, plan=0, chunk_bytes=32768):
        self.transfer.copy(plan=plan, chunk_bytes=chunk_bytes)
        torch.npu.synchronize()
        dist.barrier()

    def close(self):
        torch.npu.synchronize()
        self.host = None
        close_host(self.transfer)
        close_device_pool(self.device_pool)

# SPDX-License-Identifier: MIT
"""Sharded Host H2D that gathers every block into all ranks' HBM output.

The destination blocks are ordinary device HBM, not a communication workspace:
each rank wraps a caller-created NPU tensor in FabricDevicePool, which shares
its storage through TorchNPU's allocator IPC API. A peer therefore writes another
rank's final output blocks as plain device addresses, and downstream consumers
read the local region directly with no extra copy.
"""
import torch
from xllm_kernel import _npu_binding  # noqa: F401


def host_pid():
    """Return this process's Host PID for Fabric share authorization."""
    return torch.ops.xllm_kernel.fabric_h2d_allgather_host_pid()


class FabricGroupH2DAllGather:
    """One Host payload shared by every rank, one fused kernel per call.

    Rank 0 owns the physical Host allocation and publishes count/pairs from the
    CPU. Every rank imports the same physical bytes into its own device address
    space, reads its pair shard directly from Host Fabric storage and writes each
    block into every rank's HBM output region.

    Construct with a signal workspace and a registered FabricDevicePool.
    Distribute ``host_export()`` to every rank, authorize the gathered Host PIDs
    before any importer attaches, then ``attach_host`` on every rank. Initialization and CPU
    publication stay outside graph capture. Each call submits one AIV kernel on
    the current NPU stream; a stream event recorded after it marks this rank's
    complete output.
    """

    def __init__(self, workspace, device_pool, *, host_bytes,
                 max_pairs=16384, plan_slots=1, numa_node=-1,
                 page_bytes=2 * 1024 * 1024, rank, world_size):
        self.workspace = workspace
        self.device_pool = device_pool
        self.rank, self.world_size = rank, world_size
        self._block_bytes = device_pool.block_bytes
        self._host_bytes = host_bytes
        self._context = torch.classes.xllm_kernel.FabricGroupH2DAllGatherContext(
            workspace, device_pool._context, host_bytes, max_pairs,
            numa_node, page_bytes, plan_slots, rank, world_size)
        self.output = device_pool.tensor

    def host_export(self):
        """Return the owner's opaque CPU UINT8 Host descriptor (152 bytes).

        Send the bytes through Gloo or RPC. A3 carries a driver Fabric handle;
        A2 carries a memfd reference and requires the same PID namespace and UID.
        The owner must remain alive through every peer attachment.
        """
        return self._context.host_export()

    def host_authorize(self, pids):
        """Authorize importer Host PIDs on A3; A2 uses Linux UID permissions."""
        self._context.host_authorize(pids)

    def attach_host(self, descriptor):
        """Map the shared physical Host payload into this rank's device."""
        self._context.attach_host(descriptor)

    @property
    def host(self):
        """CPU UINT8 view of the Host payload; owner only."""
        return self._context.host_buffer()

    def write_plan(self, pairs, *, plan=0):
        """Publish CPU (Host source, output destination) block IDs into a slot."""
        self._context.write_plan(pairs, plan)

    def set_h2d_pairs(self, pairs, *, slot=0):
        """Publish a plan the way the single-rank transfer API does."""
        self.write_plan(pairs, plan=slot)

    def initialize_workspace(self):
        """Finish zeroing this rank's signals; synchronize ranks before use."""
        self._context.initialize_workspace()

    def copy(self, *, plan=0, chunk_bytes=32768):
        """Run the fused sharded H2D plus AllGather on the current stream."""
        self._context.copy(self.workspace, chunk_bytes, plan)

    def submit_h2d_allgather(self, stream=None, *, slot=0, chunk_bytes=32768):
        """Submit one fused call on an explicit NPU stream, like submit_h2d."""
        if stream is None:
            self.copy(plan=slot, chunk_bytes=chunk_bytes)
            return
        with torch.npu.stream(stream):
            self.copy(plan=slot, chunk_bytes=chunk_bytes)

    def memory_info(self):
        """Return registered sizes, control layout and output geometry."""
        return dict(self._context.memory_info())

    def close(self):
        """Release the Host payload mapping; the device pool registration closes separately."""
        self._context.close()

# SPDX-License-Identifier: MIT
"""Block pools and one-rank asynchronous Host Fabric transfers."""
from functools import cache
from importlib.resources import files

import torch


@cache
def _load_binding() -> None:
    import torch_npu  # noqa: F401

    library = files("xllm_kernel") / "ascendc_opp/xllm_kernel/lib/libfabric_block_copy.so"
    torch.ops.load_library(str(library))


class FabricHostPool:
    """Own Host payload and control arenas, independently of HBM.

    ``tensor`` is a CPU UINT8 [block_num, block_bytes] view. Initialize once
    outside graph capture. Keep it alive through every transfer and consumer;
    synchronize them before closing. CPU views are invalid after close.

    A2/A3 default to physical 2 MiB HugeTLB pages with MAPPED registration.
    Reserve huge pages before allocation; missing capacity fails without
    falling back. ``page_bytes`` also accepts 1 GiB for HugeTLB payloads;
    HugeTLB control arenas always use 2 MiB pages. Explicit ``allocation="sdk"``
    uses SDK-pinned storage, where 2 MiB only sets arena rounding.
    ``numa_node`` must be -1.
    """

    def __init__(self, *, device, block_bytes, block_num, numa_node=-1,
                 page_bytes=2 * 1024 * 1024, allocation="hugetlb"):
        _load_binding()
        self._context = torch.classes.xllm_kernel.FabricHostPool(
            device, block_bytes, block_num, numa_node, page_bytes, allocation)
        self.tensor = self._context.tensor()

    @property
    def block_bytes(self):
        return self._context.block_bytes()

    @property
    def block_num(self):
        return self._context.block_num()

    @property
    def device(self):
        """The NPU index into which this pool is mapped."""
        return self._context.device()

    def memory_info(self):
        return self._context.memory_info()

    def close(self):
        self._context.close()


class FabricDevicePool:
    """Wrap existing contiguous ND NPU storage without copying output payload.

    Accepts typed tensors, including BF16; ``tensor`` is their UINT8 block
    view. block_num is derived from the tensor's byte size. The pool retains
    the storage independently of the original tensor object's lifetime.
    """

    def __init__(self, tensor, *, block_bytes):
        _load_binding()
        self._context = torch.classes.xllm_kernel.FabricDevicePool(tensor, block_bytes)
        self.tensor = self._context.tensor()

    @property
    def block_bytes(self):
        return self._context.block_bytes()

    @property
    def block_num(self):
        return self._context.block_num()

    @property
    def device(self):
        return self._context.device()

    def memory_info(self):
        return dict(self._context.memory_info())


class FabricBlockTransfer:
    """Bind one Host pool and one device pool with matching block_bytes.

    Borrows separate H2D/D2H controls from the Host pool, with
    ``slots_per_direction`` slots each. Multiple transfers can share pools;
    each has independent control regions. Serialize their construction and
    close when sharing a Host pool. Finish the preceding kernel before
    rewriting its slot, and finish consumers before reusing payload.
    Streams, events and graph lifetimes belong to the caller.
    """

    def __init__(self, *, host_pool, device_pool, slots_per_direction=1,
                 max_pairs=16384, chunk_bytes=32768):
        self._context = torch.classes.xllm_kernel.FabricBlockTransfer(
            host_pool._context, device_pool._context, slots_per_direction,
            max_pairs, chunk_bytes)
        self.host_pool = host_pool
        self.device_pool = device_pool

    def set_h2d_pairs(self, pairs, *, slot=0):
        """Replace a slot's CPU INT64 [count, 2] (Host src, device dst) list."""
        self._context.set_h2d_pairs(pairs, slot)

    def set_d2h_pairs(self, pairs, *, slot=0):
        """Replace a slot's CPU INT64 [count, 2] (device src, Host dst) list."""
        self._context.set_d2h_pairs(pairs, slot)

    def submit_h2d(self, stream, *, slot=0):
        """Enqueue one kernel on the supplied torch.npu.Stream."""
        self._submit(torch.ops.xllm_kernel.fabric_h2d, stream, slot)

    def submit_d2h(self, stream, *, slot=0):
        """Enqueue device-to-Host on stream; wait before CPU reads."""
        self._submit(torch.ops.xllm_kernel.fabric_d2h, stream, slot)

    def _submit(self, operation, stream, slot):
        if stream.device != self.device_pool.tensor.device:
            raise ValueError("stream must target the device pool's NPU")
        with torch.npu.stream(stream):
            operation(self.device_pool.tensor, self._context, slot)

    def memory_info(self):
        """Describe this transfer's control region within the Host pool."""
        return self._context.memory_info()

    def close(self):
        """Return these controls to the Host pool after device use completes."""
        self._context.close()

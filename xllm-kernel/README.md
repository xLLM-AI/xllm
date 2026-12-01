<!-- Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. -->

# xLLM Kernel

xLLM Kernel is the operator component for Python-defined models in xLLM. It
provides public operator APIs, implementation registration and preparation,
and standalone numerical validation and benchmarking. The package starts
with Ascend NPU support and is organized to accommodate more operator
families and backend implementations.


It features:

- Shared lazy platform detection and platform-specific backend discovery.
- Operator contracts that define numerical, mutation and aliasing semantics.
- A preparation-only registry that separates implementation selection from
  model execution.
- Adapters for existing native operators and optional package-owned extensions.
- Shared numerical validation, independent performance tools and package tests.
- A standalone Python package whose import does not load Torch, a device SDK
  or native libraries, or initialize a device.

See the development guide
([English](../docs/src/content/docs/en/dev_guide/xllm_kernel_dev.md) |
[简体中文](../docs/src/content/docs/zh/dev_guide/xllm_kernel_dev.md))
for architecture, public APIs, operator development, and validation.

## Installation

### Install the standalone package

Run the following from the **xLLM repository root**:

```bash
python -m pip install --no-build-isolation --no-deps -e ./xllm-kernel
```

For NPU builds and execution, activate the matching Torch/torch_npu, CANN and ATB
environment first. Disabling build isolation lets the native extension use those
installed headers and libraries.

### Use xllm-kernel with the xLLM wheel

The xLLM wheel includes the kernel package. Build and install it with the normal
[xLLM build prerequisites](../docs/src/content/docs/en/getting_started/quick_start.md).
`xllm-kernel` is used by the Python model executor, so launch with
`--model_impl=python` and a supported Python model.

From the repository root:

```bash
# 1. build the xLLM wheel and then install it
python setup.py bdist_wheel
python -m pip install --force-reinstall --no-deps ./dist/xllm_npu*.whl
# or
# 2. install xLLM wheel directly for development
python setup.py install
```

## Fabric block transfers on Ascend 910B / 910C

Build the kernel package in the matching CANN 9, TorchNPU and ATB environment.
Fabric is an optional build feature on A2/A3. To include all three operators,
set `SHMEM_ROOT` to a complete public [cann/shmem](https://gitcode.com/cann/shmem)
source checkout at `ecea088d28c057e67181a313cf8abfa1dc777d8a`. The fused
AllGather kernel uses its device headers, not an external transfer runtime.
Use the standalone build command above. Without `SHMEM_ROOT` the normal package
build has no Fabric bindings. An invalid supplied root fails the Fabric build;
no transfer implementation is selected at runtime instead. Ascend950 does not
build these kernels or require these headers.

`xllm_kernel.ops.kv_cache.fabric_h2d` provides `FabricHostPool`,
`FabricDevicePool` and `FabricBlockTransfer`. The Host pool owns mapped pages and
per-transfer control slots; the device pool borrows a contiguous ND tensor,
including its storage offset. Both pools use the same 32-byte-aligned block
size but need not have the same number of blocks. Host allocation defaults to
reserved HugeTLB pages; `allocation="sdk"` explicitly selects SDK-pinned Host
memory instead. Neither mode substitutes for the other on allocation failure.

```python
from xllm_kernel.ops.kv_cache.fabric_h2d import FabricBlockTransfer, FabricDevicePool, FabricHostPool

host = FabricHostPool(device=kv.device.index, block_bytes=block_bytes, block_num=host_blocks)
device = FabricDevicePool(kv, block_bytes=block_bytes)
transfer = FabricBlockTransfer(host_pool=host, device_pool=device)
transfer.set_h2d_pairs(pairs)  # CPU int64 [N, 2]: Host source, HBM destination
transfer.submit_h2d(copy_stream)
ready.record(copy_stream)
compute_stream.wait_event(ready)
```

Prefill restores do not enqueue per-block copies. Each vector core reads the
published count and its part of the block-ID table from mapped Host memory,
then streams the selected blocks through two buffers into the existing HBM
tensor. `set_d2h_pairs` / `submit_d2h` reverse the endpoints and use independent
slots. Validate and publish an entire table before submitting it; source IDs may
repeat but destination IDs must be unique. Do not overwrite a slot or release
a pool while its kernel is in flight. A later consumer on a different stream
must wait for completion; the CPU must wait before reading a D2H destination.

`xllm_kernel.ops.kv_cache.fabric_h2d_allgather.FabricGroupH2DAllGather` uses
one shared Host source, separately registered final HBM tensors and an ACLSHMEM
signal workspace. Rank zero publishes one block table. Every rank reads its
shard and writes the selected destinations on every peer, without a second
copy from a collective output buffer. Refer to the group's API for the export,
authorization and attach sequence before the first submission.

Run the single-rank regression with `python -m pytest -q xllm-kernel/test/npu/test_fabric_h2d_npu.py`.
It requires reserved 2 MiB Host huge pages for the default allocator. The
separate two-rank AllGather test also needs the matching public ACLSHMEM Python
binding and a symmetric workspace. These transfer operators are MIT-licensed;
see [the accompanying notice](csrc/fabric_transfer/LICENSE).

## Acknowledgment

- [TokenSpeed](https://github.com/lightseekorg/tokenspeed) - xLLM Kernel draws inspiration from TokenSpeed's kernel architecture design.

<!-- Copyright 2026 The xLLM Authors. Licensed under Apache-2.0. -->

# xLLM Kernel

xLLM Kernel is the operator component for xLLM model executors. It
provides public operator APIs, implementation registration and preparation,
and standalone numerical validation and benchmarking. NPU model operators
live in this package. CUDA implementations remain in the parent project's
`xllm/python/kernels_cuda/` directory.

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

## NPU entry points

The worker calls `xllm_kernel.initialize_model_ops()` after registering native
operators and setting up the device. Models then use `import xllm_kernel`
and call functions such as `xllm_kernel.rms_norm(hidden, weight, eps)`.
A standalone caller can select just the operators it needs and import the
public API by family.

```python
import torch
import torch_npu
import xllm_kernel
from xllm_kernel.ops.normalization import rms_norm

torch.npu.init()
xllm_kernel.initialize(device="npu", operations=("rms_norm",))
value = torch.ones((2, 128), dtype=torch.bfloat16, device="npu")
normalized = rms_norm(value, torch.ones_like(value[0]), 1e-6)
```

The native worker builds `torch.ops.xllm_ops` from
`xllm/core/kernels/npu/CMakeLists.txt` in the parent project. Operators used
only by LibTorch and the TileLang AOT wrappers stay there. The worker builds
shared implementations from `csrc/npu/`, including the ACLNN wrappers in
`csrc/npu/aclnn/`. The standalone package builds `_npu.so`
from the sources in `setup.py` and registers `torch.ops.xllm_kernel`.
TileLang AOT descriptors and JIT implementations share the DSL builders in
`python/xllm_kernel/ops/`.

## Installation

### Install the standalone package

Run the following from the **xLLM repository root**:

```bash
python -m pip install --no-build-isolation --no-deps -e ./xllm-kernel
```

For NPU builds and execution, activate the matching Torch, torch_npu and CANN
environment first. The GDN kernels use the PTO-ISA headers shipped with the
CANN toolkit (`include/pto/pto-inst.hpp`). Disabling build isolation lets the
native extension use the installed headers and libraries.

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

## Acknowledgment

- [TokenSpeed](https://github.com/lightseekorg/tokenspeed) - xLLM Kernel draws inspiration from TokenSpeed's kernel architecture design.

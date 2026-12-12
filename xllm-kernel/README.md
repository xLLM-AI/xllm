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

The kernel and runtime ship as separate wheels. The runtime build uses the
installed kernel SDK when present. On a fresh checkout with the
[xLLM build prerequisites](../docs/src/content/docs/en/getting_started/quick_start.md),
run the following from the repository root to build and install both packages.

```bash
python setup.py install
```

To build wheels without installing them, use `python setup.py bdist_wheel`.
The kernel wheel exports `XLLMKernel::headers` for C++ consumers. Its NPU
build also includes native adapters, AscendC operators, TileLang objects and
Triton binaries. Set `TRITON_BINARY_PATH` before building the kernel to use a
directory of precompiled `.npubin` and `.json` files. The build reads that
directory without modifying it.

## Acknowledgment

- [TokenSpeed](https://github.com/lightseekorg/tokenspeed) - xLLM Kernel draws inspiration from TokenSpeed's kernel architecture design.

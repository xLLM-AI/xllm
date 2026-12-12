<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# xLLM Diffusion

xLLM Diffusion is an independent application in the xLLM repository, alongside
`xllm-service`. It owns diffusion generation for images, video and audio.
Its CMake project, executable, libraries, wheel and tests are built separately
from the ordinary xLLM application.

## Build and run

Use the same device toolchain and PyTorch installation for the kernel, runtime
and diffusion builds. From the repository root, run

```bash
python setup.py install --device npu --dev
cd xllm-diffusion
python setup.py install --device npu --dev
xllm-diffusion serve --model /path/to/model --model_impl python --port 9999
```

The root build reuses the installed kernel SDK when available. On a fresh
checkout, `python setup.py install` builds and installs both the kernel and
runtime wheels. To rebuild the kernel independently after changing it, run
`python -m pip install ./xllm-kernel --no-build-isolation --no-deps` first.

The kernel wheel owns device bindings, AscendC operators, compiled TileLang
objects, native Triton binaries, and its C++ SDK. The xLLM wheel owns the shared
`libxllm_core.so`, public headers, generated protocol headers, the `XLLM::core`
CMake target, and the language-model application. The diffusion wheel owns its
application, worker launcher, model implementations, Python components, and
headers. Its installation does not rebuild either dependency.

`--dev` selects `-O1` for development. Header and SDK installation also happens
in ordinary builds. Kernel and xLLM must be installed before configuring this
project. CMake reports a configuration error if either SDK is missing.

To configure diffusion directly with CMake, point it at the installed SDKs.

```bash
cmake -S xllm-diffusion -B build/diffusion \
  -DXLLM_DIR=/path/to/site-packages/xllm/lib/cmake/XLLM \
  -DXLLMKernel_DIR=/path/to/site-packages/xllm_kernel/lib/cmake/XLLMKernel \
  -DBUILD_TESTING=OFF -DCMAKE_PREFIX_PATH=/path/to/site-packages/torch/share/cmake
cmake --build build/diffusion --target xllm_diffusion spawn_worker --parallel 8
```

Diffusion can build outside the producer checkout. Its compilation uses its own
source files and the installed SDK headers and libraries.

## Architecture

`CMakeLists.txt` declares `project(xllm_diffusion)` and imports `XLLM::core`.
`libraries.cmake` defines its own `diffusion_*` targets. The shared runtime is
compiled once by xLLM and has the same public types, virtual interfaces, and
configuration objects in every consumer. Both applications and the common
Python export module link the same shared runtime library. The SDK supplies the
same pybind11 headers used by PyTorch's type casters, including for consumers
that embed Python on worker threads.

The application registers its worker factory, worker service and collective
communicator during startup. Its API service derives from the common service,
and its engine owns typed execution transports that borrow the common worker
clients' RPC connections and shared-memory segments. Diffusion owns its native
input/output codecs and execution results. The shared transport owns buffer
lifetime, publication, cancellation and the packed tensor layout.

Diffusion owns `DiTModelArgs` and `DiTModelRegistry`, including component
configuration loaders and pipeline factories. The shared `ModelArgs` has the
same layout in both applications and contains no VAE or DiT configuration.
`DiTModelContext` creates a `DiTComponentContext` for each component. Components
use their diffusion arguments directly. Shared layers receive the explicit
`layer_context()` view. A reused language encoder receives a shared loader
through `make_layer_model_loader()`.

The application entry point supplies its configuration initialization, help
categories, runtime options and config dump extension to the shared server
bootstrap. The shared config, help formatter and server bootstrap do not depend
on diffusion headers. The API and worker transport still use the published
schemas and explicit backend registration to connect application implementations.

| Directory | Responsibility |
| --- | --- |
| `models/` | Pipelines, transformers, encoders, VAEs, denoising schedulers and model selection |
| `model/`, `model_context/`, `model_loader/` | Model contracts, checkpoint arguments, execution context and component loading |
| `request/`, `batch/` | Generation inputs, media decoding, validation and batching |
| `scheduler/`, `runtime/`, `distributed_runtime/` | Scheduling, execution, workers and master orchestration |
| `parallel_state/` | Diffusion process group mapping and collectives |
| `config/` | Diffusion and Cache-DiT configuration |
| `api_service/` | Image, video and audio generation handlers |
| `python/dit/` | Python components, pipelines, parallel execution and Cache-DiT adapters |
| `python/xllm_diffusion/` | Installed application launcher |
| `tests/` | Diffusion tests and shared transport integration coverage |

Device primitives, kernels, weight storage and server bootstrap remain shared.
The protobuf schemas in `xllm/proto/` are the published API and worker RPC
contract, including diffusion messages. They retain their existing package,
field numbers, generated header paths and RPC names for both applications.
Autoregressive speculative decoding remains in xLLM's LLM runtime.

Python components keep the `xllm.python.dit` namespace. The diffusion wheel adds
this subpackage without replacing xLLM's parent packages. Source checkouts expose
`python/dit/` through the same namespace. Native extensions use the installed
common SDK and the diffusion headers when needed. Descriptor version 5 validates
the common runtime build and toolchain. Both applications share one runtime ABI.

## Validation

The C++ tests require GoogleTest. If it is outside the default CMake search
path, set `CMAKE_ARGS=-DGTest_DIR=/path/to/share/gtest` in the environment.
Run a single target or the entire suite from this directory.

```bash
python setup.py test --device npu --test-name dit_request_params_test
python setup.py test --device npu
```

Or configure the standalone CMake project with `-DBUILD_TESTING=ON`, build the
required targets, and run CTest from its build directory. Diffusion transport and
model tests link the installed common runtime. Shared language-model tests run in
the xLLM project.

On NPU, CTest also registers the Python tests. `tests/python/conftest.py`
initializes the installed runtime and device, then loads the diffusion modules
from this checkout. To run a single Python file from the repository root, use

```bash
python -m pytest -q xllm-diffusion/tests/python/test_cache_dit.py
```

Use idle devices for NPU tests. Run the distributed model test files in separate
process groups, for example:

```bash
XLLM_TEST_NPU=1 torchrun --standalone --nproc_per_node=4 \
  -m pytest -q xllm-diffusion/tests/python/test_minimax_h3_output.py
```

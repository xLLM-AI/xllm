<!-- Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# xLLM Omni

This module runs diffusion pipelines on Ascend NPUs. The C++ backend handles
requests, scheduling, distributed execution and device work. Python implements
the pipelines and their transformer, encoder and VAE components.

When launching a diffusion model with `xllm serve`, omit `--backend` and
pass `--model_impl=python`. Omni reads `model_index.json` or, if absent,
`modular_model_index.json`. It matches `_class_name` against the registered
pipelines. A recognized pipeline does not require `_diffusers_version`.

## Build the xLLM wheel

From the repository root, in the xLLM NPU build environment, run

```bash
python setup.py install --device npu
```

The build first prepares `xllm-kernel`, then builds the xLLM server and its
[native SDK](../docs/src/content/docs/en/dev_guide/native_extensions.md).
The final step invokes [setup.py](setup.py) here. The xLLM wheel includes
`xllm/libxllm_core.so`, `xllm/libxllm_omni.so` and `xllm/python/dit/`.
Existing imports such as
`xllm.python.dit.registry` work in the checkout and in the wheel.

The top-level CMake project includes the `xllm-omni` directory on every
platform. Omni registers its native targets and tests only for NPU builds.
To build just the server in a configured build tree, run
`cmake --build <build-dir> --target xllm`. This skips the Omni backend and
its protobuf generation.

## Build only the backend

Use the matching xLLM wheel, Torch, torch_npu and Ascend development environment.
From the repository root, run

```bash
cd xllm-omni
python setup.py bdist_wheel
```

By default the build locates the SDK in the installed `xllm` package.
`XLLM_NATIVE_ROOT` can point to another SDK prefix containing `libxllm_core.so`, `include/` and
`lib/cmake/XLLMNative/`. When `VCPKG_ROOT` is set, the build reuses the
dependency tree from the corresponding host build in this checkout. For another
build tree, pass the CMake toolchain and dependency paths through `CMAKE_ARGS`.
The standalone wheel and the combined xLLM wheel contain the same backend files.

For a CMake-only install, use the `omni` and `omni_python` components with
the same xLLM package directory as the install prefix. Wheel builds use
setuptools to package the Python modules.

## Code layout

| Directory | Responsibility |
| --- | --- |
| [entrypoints](entrypoints) | Backend descriptor loaded by the server before flag parsing |
| [api_service](api_service) | Image and video endpoints, input adaptation and video jobs |
| [core/framework](core/framework) | Model policies, component loading, process groups, requests and batches |
| [core/scheduler](core/scheduler) | Batching, progress, cancellation and response dispatch |
| [core/distributed_runtime](core/distributed_runtime) | Master, engine, worker RPC and checkpoint services |
| [core/transport](core/transport) | DiT payload encoding and selection of shared memory or RPC |
| [core/runtime](core/runtime) | Device execution and the Python pipeline bridge |
| [proto](proto) | Diffusion, Cache-DiT, image and video request schemas |
| [python/dit](python/dit) | Python pipelines, models, Cache-DiT and offline weight conversion |
| [tests](tests) | Native and Python backend tests |

Each directory maintains its own `CMakeLists.txt`. Parent directories use
`add_subdirectory()` to include their children. C++ directories use
`cc_library(TYPE OBJECT ...)` for their implementation files. The backend
and tests link those objects directly, including the entry point that the
server looks up by name at runtime. The header-only model context uses an
interface target.
Python packages list their modules alongside the source files.

Backend C++ types and functions live in `xllm_omni`. References to host
interfaces and messages use `xllm::` and `xllm::proto::`. The C entry points
`xllm_native_library_build_info` and `xllm_server_backend` keep their exported names.

Use `#include "xllm/..."` for host headers and `#include "xllm-omni/..."`
for backend headers. The server, Python bindings, spawned workers and backend
share `libxllm_core.so` through the `XLLM::core` target. The core owns the
configuration, registries and distributed runtime. Device kernels live in
`xllm-kernel`.

## HTTP and native RPC clients

A DiT server registers [`XllmOmniAPIService`](proto/xllm_omni_service.proto)
on the same port as the host's model discovery and control endpoints.
HTTP clients keep their existing paths. Native brpc clients should regenerate
their stubs and use `xllm::proto::XllmOmniAPIService_Stub` for generation.
The request and response fields are unchanged.

| HTTP path | Method on `xllm.proto.XllmOmniAPIService` |
| --- | --- |
| `/v1/image/generation` | `ImageGenerationHttp` or the typed RPC `ImageGeneration` |
| `/v1/video/generation` | `VideoGenerationHttp` or the typed RPC `VideoGeneration` |
| `/v1/videos` and `/v1/videos/*` | `AsyncVideoGenerationHttp` |

The host SDK installs shared schemas and headers in `include/xllm/proto/`,
including the HTTP messages, tensor types and packed execution format.
Omni compiles all five [diffusion schemas](proto) into `libxllm_omni.so`
and installs the schemas and generated headers in `include/xllm-omni/proto/`.
Use both directories on the protobuf import path when generating an Omni
client. The host and `xllm-service` compile only the host schemas.

## Distributed RPCs

The host registers `DistributeWorker` for worker initialization and health
checks and `Collective` for rendezvous. On a DiT deployment, Omni registers
two additional services from [dit.proto](proto/dit.proto) on those same
ports. `DiTWorker.ExecuteDITModel` uses the worker connection, and
`DiTCollective.Checkpoint` reports progress and checks for cancellation on
the master connection. Upgrade the master and workers together.

## Verification

The top-level test build registers `omni_server_load` to check dynamic loading,
`omni_service_load_test` to check that the module adds the diffusion RPCs
to the host descriptor pool, `xllm_omni_test` for CPU cases,
`dit_worker_service_test` for the NPU worker boundary and individual
`python_tests.*` targets for the Python suites. See the
[architecture guide](../docs/src/content/docs/en/dev_guide/dit_architecture.md)
and the [Wan2.1](../docs/src/content/docs/en/cookbook/diffusion_models/wan/wan2_1.md)
and [MiniMax-H3](../docs/src/content/docs/en/cookbook/diffusion_models/minimax/minimax_h3.md)
recipes for end-to-end requests.

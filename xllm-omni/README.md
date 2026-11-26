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

Omni runs diffusion pipelines on Ascend NPUs. Its C++ server handles requests,
scheduling and distributed execution. Python implements the pipelines and
their transformer, encoder and VAE components.

Use `xllm serve` for all models. To inspect the options for a checkpoint
without starting inference, run

```bash
xllm serve /path/to/Wan2.1-I2V-14B-480P-Diffusers --help
```

The [public launcher](../launch_server.py) at the repository root selects the
service before starting any ranks. The wheel installs it as `xllm.launch_server`.
Both services share [argument parsing](../xllm/entrypoints/launch_args.py)
and [rank management](../xllm/entrypoints/server_process.py).
The [Omni launcher](entrypoints/launch_server.py) reads
`model_index.json` or, if absent, `modular_model_index.json`. It matches
`_class_name` against the registered pipelines. A recognized pipeline does
not require `_diffusers_version`. For diffusion models, omit `--backend`
and pass `--model_impl=python`.

Each diffusion rank loads `libxllm_omni.so` through its Python binding and
starts [XllmOmniServer](server/xllm_omni_server.cpp). Language and vision-language
models use the native xLLM executable and leave this library unloaded.
Both paths use the same `xllm` command.

## Build the xLLM wheel

From the repository root, in the xLLM NPU build environment, run

```bash
python setup.py install --device npu
```

The build first prepares `xllm-kernel`, then builds the xLLM server and its
[native SDK](../docs/src/content/docs/en/dev_guide/native_extensions.md).
The final step invokes [setup.py](setup.py) here. One wheel contains three
sibling packages, `xllm`, `xllm_kernel` and `xllm_omni`. Omni owns
`xllm_omni/entrypoints/`, `xllm_omni/python/dit/`, `xllm_omni/libxllm_omni.so`
and `xllm_omni/include/xllm-omni/proto/`. The library finds the shared
`xllm/libxllm_core.so` through its relative runtime search path.

Use `xllm_omni.python.dit.registry` to import the pipeline registry. To try
Python changes from a checkout without compiling the native server, run

```bash
(cd xllm-omni && python setup.py build_py --build-lib ../build/omni-python)
export PYTHONPATH="$PWD/build/omni-python${PYTHONPATH:+:$PYTHONPATH}"
```

The top-level CMake project includes the `xllm-omni` directory on every
platform. Omni registers its native targets and tests only for NPU builds.
To build just the server in a configured build tree, run
`cmake --build <build-dir> --target xllm`. This skips the Omni library and
its protobuf generation.

## Build only the Omni library and Python package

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
The standalone wheel and the combined xLLM wheel contain the same Omni files.

For a CMake-only install, set the install prefix for both `omni` and
`omni_python` to the `xllm_omni` directory alongside the installed `xllm`
package. Wheel builds use setuptools to package the Python modules.

## Code layout

| Directory | Responsibility |
| --- | --- |
| [entrypoints](entrypoints) | Checkpoint selection, Python rank launcher and C++ server entry |
| [server](server) | Omni HTTP routes, shared control service and video shutdown |
| [api_service](api_service) | Image and video endpoints, input adaptation and video jobs |
| [core/framework](core/framework) | Model policies, component loading, process groups, requests and batches |
| [core/scheduler](core/scheduler) | Batching, progress, cancellation and response dispatch |
| [core/distributed_runtime](core/distributed_runtime) | Master, engine, worker RPC and checkpoint services |
| [core/transport](core/transport) | DiT payload encoding and selection of shared memory or RPC |
| [core/runtime](core/runtime) | Device execution and the Python pipeline bridge |
| [proto](proto) | Diffusion, Cache-DiT, image and video request schemas |
| [python/dit](python/dit) | Python pipelines, models, Cache-DiT and offline weight conversion |
| [tests](tests) | Native and Python tests |

Each directory maintains its own `CMakeLists.txt`. Parent directories use
`add_subdirectory()` to include their children. C++ directories use
`cc_library(TYPE OBJECT ...)` for their implementation files. The
`xllm_omni` shared library links these objects and the generated protobuf
objects. Native tests link that same library. Python packages list their
modules alongside the source files.

Omni's C++ namespace is `xllm_omni`. Use `xllm::` and `xllm::proto::` for
host interfaces and messages, `#include "xllm/..."` for host headers and
`#include "xllm-omni/..."` for Omni headers. The two servers, Python
bindings and spawned workers share `libxllm_core.so` through `XLLM::core`.
The core owns the common startup sequence, configuration, registries and
distributed runtime. Device kernels live in `xllm-kernel`.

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

The host SDK installs shared schemas and headers in `xllm/include/xllm/proto/`,
including the HTTP messages, tensor types and packed execution format.
Omni compiles all five [diffusion schemas](proto) into `libxllm_omni.so`
and installs the schemas and generated headers in `xllm_omni/include/xllm-omni/proto/`.
Use both directories on the protobuf import path when generating an Omni
client. The host and `xllm-service` compile only the host schemas.

To use a MiniMax-H3 server from ComfyUI, install the
[xLLM custom nodes](apps/comfyui/README.md). The examples cover both text
prompts and saved conditioning files.

## Distributed RPCs

The host registers `DistributeWorker` for worker initialization and health
checks and `Collective` for rendezvous. On a DiT deployment, Omni registers
two additional services from [dit.proto](proto/dit.proto) on those same
ports. `DiTWorker.ExecuteDITModel` uses the worker connection, and
`DiTCollective.Checkpoint` reports progress and checks for cancellation on
the master connection. Upgrade the master and workers together.

## Verification

The `diffusion_model_help` and `language_model_help` tests run the public
launcher and verify that only a diffusion checkpoint exposes DiT options.
`xllm_omni_test` covers the service descriptors and CPU cases.
`dit_worker_service_test` checks the NPU worker boundary. The
`python_tests.*` targets run the Python suites. See the
[architecture guide](../docs/src/content/docs/en/dev_guide/dit_architecture.md)
and the [Wan2.1](../docs/src/content/docs/en/cookbook/diffusion_models/wan/wan2_1.md)
and [MiniMax-H3](../docs/src/content/docs/en/cookbook/diffusion_models/minimax/minimax_h3.md)
recipes for end-to-end requests.

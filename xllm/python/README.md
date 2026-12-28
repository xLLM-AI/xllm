# xLLM Python package

[English](README.md) | [简体中文](README_zh.md)

The Python executor separates model semantics from hardware execution. Keep the
dependency direction one-way:

```text
models  ->  layers  ->  xllm_kernel
        model_executor coordinates execution
        distributed owns parallel collectives
```

## Package responsibilities

### `models/`

Model architectures, configuration interpretation, weight loading, and model
forward composition. Models describe the network in terms of layers and logical
operators.

### `layers/`

Reusable neural-network layers and parameter ownership. Simple layers call the
`xllm_kernel` package directly. A complex model may instead own distinct
`layers/<device>/<model>/` lowerings when devices require different operator
boundaries, parameter layouts, persistent workspaces, or graph lifecycle.

Qwen3.5 is the reference layout for this exception: its public model shell is
shared, while CUDA and NPU select separate decoder-layer implementations once
during construction. Backend selection must not occur inside the forward hot
path, and peer layer packages must not import one another.

### Device kernels and runtime binding

Models and layers use `import xllm_kernel` and call functions such as
`xllm_kernel.rms_norm(hidden, weight, eps)` after runtime initialization.
The worker selects the implementation once at startup.

| Device | Backend | Source |
| --- | --- | --- |
| NPU | `xllm_kernel.npu` | `xllm-kernel/python/xllm_kernel/ops/` and `xllm-kernel/csrc/npu/` |
| CUDA | `xllm.python.kernels_cuda` | `xllm/python/kernels_cuda/` |

NPU implementations are grouped by operator family. Public modules declare
contracts and startup selects implementations for the device and installed
dependencies. `xllm_kernel.npu` collects the model-facing API. Device-specific
models can also import public functions from `xllm_kernel.ops`. The xLLM wheel
includes `xllm_kernel`.

The executor owns the forward context, graph workspaces, process groups and
attention caches. For device-resident KV lengths the executor creates one
`xllm_kernel.ops.attention.fia.paged.PagedFIA` per forward. It supplies the
physical block table, lengths, `causal`, `sliding_window` and graph resources.
The wrapper selects the window pages, reuses visibility masks across layers
and passes them to FIA before task capture.

### Python DSL ownership and AOT reuse

NPU TileLang and Triton implementations live alongside their operation families.
For example, the `pack_uniform_decode_tokens` AOT adapter reuses the builder in
`xllm_kernel.ops.speculative._tilelang`. Descriptors in
`xllm/compiler/tilelang/targets/ascend/aot/` specify specializations, dispatch
fields and the exported ABI. The C++ wrappers in
`xllm/core/kernels/npu/tilelang/` invoke the compiled variants. Build tooling
can import the DSL before initializing the executor or loading native extensions.

### Platform-owned kernel APIs

Each backend declares the functions it supports in `__all__`. The package
publishes that list on `xllm_kernel` after preparing the active backend.
The supported functions may differ by device.

An existing unsupported stub may remain when its explicit
`NotImplementedError` is useful, but new operators do not require matching
stubs in every peer. The model/platform support matrix in
`model_platform_support.py` records the coarse combinations expected to work.
The registry rejects an unsupported combination before importing the model
implementation.

Semantically similar operators on different platforms may use different public
functions, Torch schemas, fusion boundaries, parameters, and model-layer
composition. Each platform's tests define its own kernel contract; do not add
a peer facade solely to make a shared complex layer compile.

### `distributed/`

Parallel process groups, topology, and collectives. Shared orchestration
selects platform-specific collective implementations in `cuda/` and `npu/`.

### `model_executor/`

Execution orchestration: eager or graph runners, forward context, attention
backend setup, cache binding, and lifecycle.

## Import and initialization

`import xllm` and `import xllm.python` do not load the native extension or
initialize kernels. Native operator registration, Python runtime
initialization, and model construction are separate steps:

| Entry point | When native code becomes available | When Python kernels initialize |
| --- | --- | --- |
| `setup.py` / AOT compilation | No extension is loaded during compilation | Not initialized |
| xLLM server with embedded Python | Native operators are supplied by the host before `ensure_python_interpreter()` initializes Python | `ensure_python_interpreter()` calls `initialize_runtime()` |
| `tests/python` via pytest | Shared initialization in `conftest.py` loads `xllm_export` before test collection | `conftest.py` then calls `initialize_runtime()` |
| Python offline inference API (`xllm.LLM`) | `_load_public_api()` loads `xllm_export` while preparing the API, before engine construction | The worker calls `initialize_runtime()` if the Python model executor is selected |

Extension loading establishes access from a Python process to xLLM's C++
engine and operators. The offline API and test setup own this step. The server
already starts with native code and embeds Python afterwards, while the build
imports DSL sources to produce that native code. Neither needs to load a
separate extension for those imports.

Loading the extension makes native operators available. `initialize_runtime()`
then initializes the platform's Python kernels; it does not load the native
library. Each entry point owns the ordering described below.

### Shared runtime initialization

Call `initialize_runtime()` after native operator registration and device
setup. On NPU, `xllm_kernel.initialize_model_ops()` prepares the operations
selected by `xllm_kernel._model_ops`. On CUDA, the worker loads the existing
`xllm.python.kernels_cuda` package, which ships only in CUDA wheels.
Both paths use `xllm_kernel.bind_model_ops()` to expose the active backend's
functions on `xllm_kernel` once per interpreter.
Model creation, weight loading and process-group setup happen separately.

### Build time and AOT compilation

On NPU, `setup.py` runs TileLang AOT compilation before the C++ build.
For example, the `pack_uniform_decode_tokens` descriptor imports
`xllm_kernel.ops.speculative._tilelang._pack_uniform_decode_tokens`. Importing its parent
packages leaves the device uninitialized. The build then produces the kernel
extension and engine and stages Python modules and device resources.

### xLLM server with embedded Python

When xLLM server selects the Python model implementation, `PyCausalLM` calls
`ensure_python_interpreter()`. That function keeps native operator registration
linked, creates an interpreter if needed, sets the package search path, imports
`xllm.python`, and calls `initialize_runtime()` before model construction.
An existing interpreter is reused. On NPU, a newly created interpreter also
runs the existing `_npu_bootstrap` adaptation before runtime initialization.

The worker supplies native operators from its linked code, so this path does
not require a separate `xllm_export` extension. `--python_model_path`, or
`XLLM_PYTHON_MODEL_PATH` when the flag is empty, selects the directory containing
the `xllm` package. With neither set, normal Python package lookup applies.

### Python tests

After building, run tests directly from the checkout root:

```bash
python -m pytest tests/python/test_model_executor.py
```

Before collecting test modules, pytest automatically loads
`tests/python/conftest.py`. It loads `xllm_export` first, then calls
`initialize_runtime()`, so tests can import model, layer, and kernel modules
normally. Test files do not need to repeat these steps. Direct pytest commands
do not build the extension.

Run the NPU Python suite with `python setup.py test --test-name python_tests`;
its per-file targets depend on `xllm_export`. CTest runs each file in a separate
pytest process, using the same `conftest.py`.

### Python offline inference API

This mode uses public Python APIs such as `xllm.LLM` to call the C++ engine:

```text
from xllm import LLM
  -> load xllm_export -> import the Python API wrapper
LLM(...)
  -> construct Options -> call C++ LLMMaster / VLMMaster -> create model workers
```

During API initialization, `_load_public_api()` loads the extension before
importing the Python API wrappers. This happens before engine or model
construction and does not initialize the Python model runtime. The C++ engine
may use either a native model or a Python model. Selecting a Python model leads
to the embedded initialization path above; API callers do not need to call
`initialize_runtime()` themselves.
Worker processes may create their own interpreters rather than reuse the API
caller's interpreter.

### Source checkouts and installed wheels

When loading `xllm_export`, source checkouts use their own standard `build/`
output matching the current Python interpreter and platform. Missing output
raises an error; no copy or link into the source package is needed. Installed
wheels load the extension inside their package. Run outside the checkout,
without placing its root ahead of the installation on `sys.path`, to use a
wheel.

Once loaded, the extension is reused in that process. Rebuilding it on disk
does not replace the loaded code; start a new process to use the new build.

With `--python_model_path` pointing to the checkout root, a service restart
picks up Python model and layer edits. Changes to C++ or Python DSL kernels
compiled into native AOT artifacts require rebuilding those artifacts.

## Decode graph preparation

`DecodeAclGraphRunner` derives the uniform width from the request count and
validates host query boundaries before capture or replay. It pads to whole
requests. Graph keys include the query width, padded token count and KV capacity.

The executor passes the same `DecodeAclGraphPreparation` from `prepare_execution`
to `warmup` and `execute` for the current forward. The backend owns causal masking
and cache addressing. `disable_graph_warmup` skips synthetic startup capture.

## Adding an operator

1. Declare the NPU contract and register the implementation in the appropriate
   family under `xllm-kernel/python/xllm_kernel/ops/`. Add it to the operation
   set in `xllm_kernel._model_ops` and export it from `xllm_kernel.npu` if
   models need it on `xllm_kernel`.
2. Put native NPU implementations used by Python in `xllm-kernel/csrc/npu/`
   and their ACLNN wrappers in `xllm-kernel/csrc/npu/aclnn/`.
   Update CMake and `xllm-kernel/setup.py` for the targets that build them.
   Keep LibTorch-only operators and AOT wrappers in `xllm/core/kernels/npu/`.
   Reuse the DSL in AOT descriptors. Declare mutations and aliases in Torch schemas.
3. Cover numerics, state updates and graph replay in `xllm-kernel/test/npu/`
   and model integration in `tests/python/`. Update `model_platform_support.py`
   when the supported model set changes.

## Adding a platform

1. Extend `PlatformEnum` and `_torch_device_type()` in
   `xllm-kernel/python/xllm_kernel/platform.py` to identify the device.
2. Register the device implementations in `xllm_kernel.ops`. Export the API
   needed by the supported models and isolate device-specific dependencies.
3. Prepare the device operations at worker startup and call
   `xllm_kernel.bind_model_ops()` with the backend module.
4. Check package contents with `python setup.py build --device <device>`.
   Mark the model supported in `model_platform_support.py` once its platform
   path passes functional tests.

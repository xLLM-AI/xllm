---
title: "Native C++ Extensions"
---

<!-- Copyright 2026 The xLLM Authors. -->

xLLM can load native shared libraries before it queries model or executor
registries. A library registers implementations with the existing `REGISTER_*`
macros and uses the host's registry singleton. The extension must be built with
the SDK installed alongside the exact xLLM build that will load it.

## Build the SDK

Building xLLM and its extensions requires CMake 3.27 or newer.
The normal xLLM installation includes C++ headers and the CMake package
`XLLMNative`. Build and install xLLM with the same device, Torch, compiler, and
C++ ABI settings used by the extension:

```sh
python setup.py install --dev
```

The wheel contains the runtime, headers (including generated headers) under
`xllm/include/`, and CMake configuration under `xllm/lib/cmake/XLLMNative/`.
`--dev` compiles with `-O1`; omit it for a release build, which also includes the
SDK. After installation, add the Python package directory to the extension's
`CMAKE_PREFIX_PATH`:

```sh
XLLM_PREFIX=$(python -I -c 'import importlib.util; print(next(iter(importlib.util.find_spec("xllm").submodule_search_locations)))')
cmake -S /path/to/extension -B /path/to/extension/build -DCMAKE_PREFIX_PATH="$XLLM_PREFIX"
```

The extension's build environment must still provide Torch, glog, gflags, Folly,
Boost, Protobuf, Abseil, and nlohmann_json. With a direct CMake build, use
`cmake --install <build-directory> --prefix /opt/xllm` to install the same SDK.

Release builds made from a source archive should pass the exact source revision
used to build the extension, for example
`-DNATIVE_LIBRARY_BUILD_REVISION=0123456789abcdef`. A package build must not leave
this value as `unknown`, because the host rejects extensions without a known
revision.

For NPU builds, set `NPU_HOME_PATH`, `ATB_HOME_PATH`, and
`PYTORCH_NPU_INSTALL_PATH` when configuring the consumer. They identify the
matching CANN, ATB, and torch_npu headers. The SDK does not link xLLM's static
`models` or `runtime` archives into an extension.

For MLU builds, set `NEUWARE_HOME` and `PYTORCH_MLU_INSTALL_PATH` to the matching
Neuware SDK and torch_mlu package. For MUSA builds, set `MUSA_HOME` and
`TORCH_MUSA_PYTHONPATH` to the matching MUSA SDK and TorchMusa CMake package
prefix. The consumer resolves these headers from its own vendor installation.

The SDK exports `XLLM::core` for backends that use the shared runtime directly.
It resolves to `libxllm_core.so` in the installed xLLM package. List
`XLLM::core` before `XLLM::native_extension` in `target_link_libraries` so
protobuf and Abseil symbols resolve to the host runtime before the linker
searches Torch's static dependencies.

## Build an extension

Use the installed interface target for headers, Torch's ABI flags, and backend
definitions. Include the descriptor macro once in the DSO and use the same
static registration macros as built-in implementations:

```cmake
cmake_minimum_required(VERSION 3.27)
find_package(XLLMNative CONFIG REQUIRED)
add_library(example_executor SHARED example_executor.cpp)
target_link_libraries(example_executor PRIVATE XLLM::native_extension)
set_target_properties(example_executor PROPERTIES PREFIX "")
```

```cpp
#include "core/common/native_library.h"
#include "core/runtime/executor_impl_factory.h"

DEFINE_NATIVE_LIBRARY()
REGISTER_EXECUTOR("llm", "custom", ExampleExecutor, 100);
```

`extension_impl` selects an extension family across component registries,
including models and executors. The original `model_impl` setting continues to
select the model backend (`native` or `python`); it does not select extensions.
Each registry chooses the highest-priority registration for its concrete type
and implementation family. Equal priorities keep the first registration.

Text and multimodal extensions derive from `CausalLM` in
`core/framework/model/causal_lm.h` and register with `REGISTER_CAUSAL_LM`.
The macro detects multimodal extensions at compile time by their public
overrides of `encode` and `get_input_embeddings`. Text extensions inherit
both defaults. Overriding only one of these methods is a compile error.

To migrate a `CausalVLM` subclass, update the include and base class, keep
both overrides and replace the old registration macro with `REGISTER_CAUSAL_LM`.
Use `REGISTER_CAUSAL_LM_WITH_VARNAME` for an explicit variable name.
Rebuild against the matching SDK.

A checkpoint can register both modes under the same model name and
extension family. `ModelArgs::supports_multimodal()` selects the
loading mode, and each mode has independent priorities. If an extension family
registers only one mode, the other keeps its usual model backend. If the family
registers the selected mode but lacks the requested model, loading fails.

Built-in native modules use `REGISTER_CAUSAL_MODEL` for both modes. The
adapter detects `get_multimodal_embeddings` at compile time. Text and
multimodal modules can register under the same name without a variable alias.

Direct registry callers use `ModelRegistry::register_causal_factory` and
`ModelRegistry::get_causal_factory`. Pass `false` for text or `true` for
multimodal as the third argument, `multimodal`. Both factories return
`std::unique_ptr<CausalLM>`.

```cpp
#include "models/model_registry.h"

REGISTER_CAUSAL_LM(example_model, "custom", ExampleCausalLM, 100);
REGISTER_CAUSAL_LM(example_model, "custom", ExampleMultimodalModel, 100);
```

Start xLLM with the matching extension family, for example
`--extension_impl=custom`. An unknown family is rejected. If the family has no
registrations for a component category, that component keeps its normal
selection. This allows an extension to replace only models or only executors.
If the family registers that category, it must supply the requested concrete
type; a missing registration is an error. New component categories can use the
same family selector and catalog.

Family names must not use the reserved model backend names `native`, `cpp`,
`auto`, `python`, or `py`, or an empty string.

Native model extensions require the native model backend. Their model types
are resolved before the built-in NPU backend aliases, so an extension can
replace a supported model type without exposing its class implementation to
the host. On NPU, a selected model extension uses `TORCH` when
`npu_kernel_backend=AUTO`. The remaining NPU model implementations use
`TORCH`. A new model type can also register as `native` and use the default model selection
once its factory has been loaded.

The four-argument `REGISTER_EXECUTOR` example registers a family-specific
executor. Existing two-argument registrations and three-argument registrations
with a priority retain the default selection. A model can also return a
registered executor key from `CausalLM::executor_type()`; the executor factory
applies the selected extension family to that key. The extension owns the
subclass and its kernels; xLLM owns the registry, lifecycle, streams, caches,
and factory call.

The descriptor records the xLLM source revision, Torch version, compiler,
standard library and C++ ABI, architecture, pointer width, enabled device
support.
The current descriptor is version 4. Rebuild extensions with the matching SDK
when updating xLLM. Only diffusion ranks load `libxllm_omni.so`, through
the Python binding selected by `xllm serve`. Leave it out of
`XLLM_NATIVE_LIBRARIES`.
The loader checks these fields after the DSO's static initializers
run and terminates startup on a mismatch. This check detects accidental ABI
mismatches; it does not authenticate the extension.

## Load extensions

Set `XLLM_NATIVE_LIBRARIES` to a colon-separated list of absolute shared-library
paths before starting xLLM:

```sh
XLLM_NATIVE_LIBRARIES=/opt/xllm/plugins/example_executor.so \
  xllm serve /models/example --extension_impl=custom
```

Spawned workers inherit the same environment variable and receive the selected
`model_impl` backend and `extension_impl` family from the parent process. The
Python module and C/C++ APIs load extensions before model creation or registry
queries. Set the selector on each public API instance: pass
`extension_impl="custom"` to Python `LLM`, `VLM`, or `Embedding`; set
`Options::extension_impl("custom")` for direct master construction; or set the
`extension_impl` field on the C/C++ initialization options. Empty selectors
preserve normal component selection, and one instance's choice does not change
another's. The C initialization structure is ABI version 2; rebuild callers
against the matching headers and library.

Libraries are loaded once and remain resident for the process lifetime because
registered factories, objects, and vtables may refer to their code. Unloading,
hot reload, and registering from an already running request are unsupported.

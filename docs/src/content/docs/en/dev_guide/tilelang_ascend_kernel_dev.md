---
title: "TileLang Kernel Development on Ascend NPU"
---

This guide uses the production `pack_uniform_decode_tokens` kernel to explain the Ascend TileLang AOT path. Run build and test commands from the repository root inside an NPU container.

## 1. Locate the Implementation

The implementation spans four layers:

| Layer | File |
| --- | --- |
| TileLang DSL | `xllm-kernel/python/xllm_kernel/ops/speculative/_tilelang/_pack_uniform_decode_tokens.py` |
| Supported query widths and compiler settings | `xllm-kernel/python/xllm_kernel/_tilelang_config.py` |
| AOT descriptor | `xllm/compiler/tilelang/targets/ascend/aot/pack_uniform_decode_tokens.py` |
| C++ runtime wrapper | `xllm/core/kernels/npu/tilelang/pack_uniform_decode_tokens_wrapper.cpp` |

The MTP worker in `xllm/core/runtime/mtp_worker_impl.cpp` packs the base token and draft tokens into the decode buffer. The C++ wrapper selects a compiled kernel from the generated registry.

The former `rope`, `shared_linear_state_indices`, `fused_sigmoid_gating_delta_rule`, and `chunk_gated_delta_rule_fwd_h` AOT implementations have been removed. Use an active descriptor when adding a kernel or specialization.

## 2. Choose the Scope

Add a **specialization** when the kernel, wrapper ABI, and runtime dispatch fields stay the same. Update `SPECIALIZATIONS` and regenerate the registry.

Add a **kernel** when introducing a new operator. Implement its DSL and AOT descriptor, generate the registry, add a wrapper, and register it in CMake.

Implement and validate the Python kernel before writing the C++ dispatch. Check precision and supported shapes at the owning boundary. Wrappers should pass pointers to existing tensor storage; handle required layouts in the kernel or its caller.

## 3. Define the AOT Descriptor

Descriptors inherit `TilelangKernel`, carry `@register_kernel`, and declare:

- `DISPATCH_SCHEMA`: typed fields used by runtime dispatch;
- `SPECIALIZATIONS`: compiled parameter combinations with unique `variant_key` values;
- `generate_source(...)`: lowers the DSL into Ascend-C source;
- `DEPENDENCY_MODULES`: modules whose source changes invalidate the build cache.

The `pack_uniform_decode_tokens` descriptor uses one dispatch field, `query_width`. The supported widths 4, 5 and 6 produce `token_w4`, `token_w5` and `token_w6`. Include the DSL and the utility module in `DEPENDENCY_MODULES`.

The current lowering calls:

```python
tilelang.disable_cache()
kernel = build_pack_uniform_decode_tokens_kernel(query_width)
with tilelang.tvm.transform.PassContext(opt_level=3, config=tilelang_utils.DEFAULT_ASCEND_PASS_CONFIGS):
    lowered = tilelang.engine.lower(kernel)
return lowered.kernel_source
```

Use the existing descriptor's imports and validation when extending it. Keep the runtime ABI aligned with the lowering: every runtime argument must participate in the kernel or be removed.

The wrapper selects a specialization by query width and passes the batch size to the kernel at runtime. For example, three draft tokens and one base token select `token_w4`.

## 4. Generate and Inspect Artifacts

The build image must provide a complete TileLang Ascend installation. The launcher resolves the installed package; set `TL_ROOT` only when selecting another complete installation.

Generate an isolated set of artifacts for debugging:

```bash
python xllm/compiler/tilelang_launcher.py compile-kernels \
  --target ascend \
  --device a2 \
  --output-root .tmp/tilelang_debug \
  --kernels pack_uniform_decode_tokens \
  --force
```

Use `a3` or `a5` instead of `a2` when targeting those platforms. The command compiles the registered specializations of the selected kernel.

Inspect:

- `.tmp/tilelang_debug/targets/ascend/pack_uniform_decode_tokens/token_w4/pack_uniform_decode_tokens_token_w4_kernel.cpp` for generated Ascend-C;
- `.tmp/tilelang_debug/targets/ascend/pack_uniform_decode_tokens/registry.inc` for runtime dispatch types, entries, and the exported ABI;
- `.tmp/tilelang_debug/targets/ascend/pack_uniform_decode_tokens/manifest.json` for object paths and the complete variant record.

When comparing code generation, save the generated source before editing the DSL, regenerate with `--force`, and compare the two sources. Keep debug output separate from the main build directory.

## 5. Wire the C++ Wrapper

Declare the public API in `xllm/core/kernels/npu/tilelang/tilelang_ops_api.h`. The wrapper includes its generated registry through the CMake-provided macro:

```cpp
#ifndef XLLM_TL_PACK_UNIFORM_DECODE_TOKENS_REGISTRY_INC
#error "XLLM_TL_PACK_UNIFORM_DECODE_TOKENS_REGISTRY_INC is not defined"
#endif

#include XLLM_TL_PACK_UNIFORM_DECODE_TOKENS_REGISTRY_INC
```

The generated registry owns specialization types, kernel function types, factories, lookups, and available variant names. Use `make_pack_uniform_decode_tokens_specialization(...)` and `find_pack_uniform_decode_tokens_kernel_entry(...)`; do not duplicate those definitions manually. Use the shared `to_tilelang_dtype(...)` helper for dtype conversion.

The wrapper checks the input tensors, selects a specialization, and launches it on the current NPU stream. This kernel writes directly to the caller’s persistent buffer. Preserve the ABI argument order generated from the DSL.

Register the wrapper in `xllm/core/kernels/npu/tilelang/CMakeLists.txt`:

```cmake
tilelang_register_runtime_kernel(
  NAME pack_uniform_decode_tokens
  WRAPPER_SRCS pack_uniform_decode_tokens_wrapper.cpp
)
```

CMake consumes `manifest.json`, links the compiled objects, and defines the registry include macro. Register a production caller as well; a descriptor and wrapper alone do not establish a runtime execution path.

## 6. Validate

Start with syntax checks:

```bash
python -m py_compile \
  xllm-kernel/python/xllm_kernel/ops/speculative/_tilelang/_pack_uniform_decode_tokens.py \
  xllm/compiler/tilelang/targets/ascend/aot/pack_uniform_decode_tokens.py
```

The wrapper test exercises the registered widths and checks the packed output on the NPU.

Build and install from the repository root, then run the focused wrapper test:

```bash
python setup.py install --device npu
python setup.py test --test-name pack_uniform_decode_tokens_wrapper_test --device npu
```

Check that the selected NPU is idle before running device tests. Cover supported shapes, precision, and runtime dispatch behavior through production entry points. After editing C++ files, apply clang-format 20.1.6 with the repository `.clang-format`.

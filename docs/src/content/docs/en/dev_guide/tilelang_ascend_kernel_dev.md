---
title: "TileLang Kernel Development on Ascend NPU"
---

This guide uses the production `fused_gdn_gating` kernel to explain the Ascend TileLang AOT path. Run build and test commands from the repository root inside an NPU container.

## 1. Locate the Implementation

The implementation spans four layers:

| Layer | File |
| --- | --- |
| Shared TileLang DSL | `xllm-kernel/python/xllm_kernel/ops/attention/gdn/_tilelang/_fused_gdn_gating.py` |
| AOT settings and Python reference checks | `xllm/python/kernels_npu/tilelang/fused_gdn_gating.py` |
| AOT descriptor | `xllm/compiler/tilelang/targets/ascend/aot/fused_gdn_gating.py` |
| C++ runtime wrapper | `xllm/core/kernels/npu/tilelang/fused_gdn_gating_wrapper.cpp` |

The Python runtime adapter in `xllm_kernel.ops.attention.gdn.tilelang` uses JIT compilation. The xLLM C++ runtime uses AOT objects and the generated registry. Sharing DSL code does not make the two build paths interchangeable.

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

For `fused_gdn_gating`, the dispatch fields are `batch_size`, `num_heads`, and `dtype`. Its variants use names such as `bs2_nh32_bf16`. The descriptor imports the shared DSL and its source-tree AOT settings; both belong in `DEPENDENCY_MODULES`.

The current lowering calls:

```python
tilelang.disable_cache()
tilelang_kernel = build_fused_gdn_gating_kernel(
    batch_size=batch_size,
    compile_max_batch=DEFAULT_MAX_BATCH,
    num_heads=num_heads,
    vec_core_num=MAX_VEC_CORE_NUM,
)
with tilelang.tvm.transform.PassContext(opt_level=3, config=GDN_GATING_PASS_CONFIGS):
    kernel = tilelang.engine.lower(tilelang_kernel)
return kernel.kernel_source
```

Use the existing descriptor's imports and validation when extending it. Keep the runtime ABI aligned with the lowering: every runtime argument must participate in the kernel or be removed.

Compile-time dispatch fields and runtime dimensions have different roles. This kernel selects a launch configuration using a compiled batch-size specialization, while the actual batch length is also passed at runtime. Inspect both the descriptor and wrapper before changing either value.

## 4. Generate and Inspect Artifacts

The build image must provide a complete TileLang Ascend installation. The launcher resolves the installed package; set `TL_ROOT` only when selecting another complete installation.

Generate an isolated set of artifacts for debugging:

```bash
python xllm/compiler/tilelang_launcher.py compile-kernels \
  --target ascend \
  --device a2 \
  --output-root .tmp/tilelang_debug \
  --kernels fused_gdn_gating \
  --force
```

Use `a3` or `a5` instead of `a2` when targeting those platforms. The command compiles the registered specializations of the selected kernel.

Inspect:

- `.tmp/tilelang_debug/targets/ascend/fused_gdn_gating/bs2_nh32_bf16/fused_gdn_gating_bs2_nh32_bf16_kernel.cpp` for generated Ascend-C;
- `.tmp/tilelang_debug/targets/ascend/fused_gdn_gating/registry.inc` for runtime dispatch types, entries, and the exported ABI;
- `.tmp/tilelang_debug/targets/ascend/fused_gdn_gating/manifest.json` for object paths and the complete variant record.

When comparing code generation, save the generated source before editing the DSL, regenerate with `--force`, and compare the two sources. Keep debug output separate from the main build directory.

## 5. Wire the C++ Wrapper

Declare the public API in `xllm/core/kernels/npu/tilelang/tilelang_ops_api.h`. The wrapper includes its generated registry through the CMake-provided macro:

```cpp
#ifndef XLLM_TL_FUSED_GDN_GATING_REGISTRY_INC
#error "XLLM_TL_FUSED_GDN_GATING_REGISTRY_INC is not defined"
#endif

#include XLLM_TL_FUSED_GDN_GATING_REGISTRY_INC
```

The generated registry owns specialization types, kernel function types, factories, lookups, and available variant names. Use `make_fused_gdn_gating_specialization(...)` and `find_fused_gdn_gating_kernel_entry(...)`; do not duplicate those definitions manually. Use the shared `to_tilelang_dtype(...)` helper for dtype conversion.

The wrapper owns input checks, selection of a supported specialization, output allocation, the NPU stream, and the launch. Preserve the ABI argument order generated from the DSL. Unexpected execution failures should propagate through the established runtime failure contract.

Register the wrapper in `xllm/core/kernels/npu/tilelang/CMakeLists.txt`:

```cmake
tilelang_register_runtime_kernel(
  NAME fused_gdn_gating
  WRAPPER_SRCS fused_gdn_gating_wrapper.cpp
)
```

CMake consumes `manifest.json`, links the compiled objects, and defines the registry include macro. Register a production caller as well; a descriptor and wrapper alone do not establish a runtime execution path.

## 6. Validate

Start with syntax checks:

```bash
python -m py_compile \
  xllm/python/kernels_npu/tilelang/fused_gdn_gating.py \
  xllm/compiler/tilelang/targets/ascend/aot/fused_gdn_gating.py
```

For a direct source export and Python reference check, use module execution:

```bash
cd xllm
PYTHONPATH="$PWD:$PWD/..:$PWD/../xllm-kernel/python" \
  python -m compiler.tilelang.targets.ascend.aot.fused_gdn_gating \
  --output ../.tmp/fused_gdn_gating.cpp --ref-num-heads-list 16 32 48 64 128
```

Pass `--skip-ref-check` for source generation without executing the NPU reference suite. Ensure the output directory exists.

Build and install from the repository root, then run the focused wrapper test:

```bash
python setup.py install --device npu
python setup.py test --test-name fused_gdn_gating_wrapper_test --device npu
```

Check that the selected NPU is idle before running device tests. Cover supported shapes, precision, and runtime dispatch behavior through production entry points. After editing C++ files, apply clang-format 20.1.6 with the repository `.clang-format`.

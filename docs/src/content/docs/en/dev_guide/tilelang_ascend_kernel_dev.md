---
title: "TileLang Kernel Development on Ascend NPU"
---

This guide uses the production `split_qkv_rmsnorm_mrope` kernel to explain the Ascend TileLang AOT path. Run build and test commands from the repository root inside an NPU container.

## 1. Locate the Implementation

The implementation spans four layers:

| Layer | File |
| --- | --- |
| Shared TileLang DSL | `xllm-kernel/python/xllm_kernel/ops/positional_encoding/_tilelang/_mrope_tilelang.py` |
| AOT settings and Python reference checks | `xllm/python/kernels_npu/tilelang/split_qkv_rmsnorm_mrope.py` |
| AOT descriptor | `xllm/compiler/tilelang/targets/ascend/aot/split_qkv_rmsnorm_mrope.py` |
| C++ runtime wrapper | `xllm/core/kernels/npu/tilelang/split_qkv_rmsnorm_mrope_wrapper.cpp` |

The Python runtime adapter in `xllm_kernel.ops.positional_encoding.tilelang` uses JIT compilation. The xLLM C++ runtime uses AOT objects and the generated registry. Sharing DSL code does not make the two build paths interchangeable.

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

For `split_qkv_rmsnorm_mrope`, the dispatch fields are `head_size`, `rope_dim`, `num_tokens`, `num_q_heads`, `num_kv_heads`, and `dtype`. Its variants use names such as `hs256_rd64_nt16_qh16_kvh4_bf16`. List the shared DSL, mRoPE geometry, AOT settings and utilities in `DEPENDENCY_MODULES`.

The current lowering calls:

```python
tilelang.disable_cache()
tilelang_kernel = build_split_qkv_rmsnorm_mrope_kernel(
    head_size=head_size,
    rope_dim=rope_dim,
    num_q_heads=num_q_heads,
    num_kv_heads=num_kv_heads,
    vec_core_num=detect_vec_core_num(),
    max_num_tokens=num_tokens,
)
with tilelang.tvm.transform.PassContext(opt_level=3, config=KERNEL_PASS_CONFIGS):
    kernel = tilelang.engine.lower(tilelang_kernel)
return kernel.kernel_source
```

Use the existing descriptor's imports and validation when extending it. Keep the runtime ABI aligned with the lowering: every runtime argument must participate in the kernel or be removed.

Compile-time dispatch fields and runtime dimensions have different roles. The wrapper selects a compiled token count for the launch and passes the actual token count to the kernel at runtime. Inspect both the descriptor and wrapper before changing either value.

## 4. Generate and Inspect Artifacts

The build image must provide a complete TileLang Ascend installation. The launcher resolves the installed package; set `TL_ROOT` only when selecting another complete installation.

Generate an isolated set of artifacts for debugging:

```bash
python xllm/compiler/tilelang_launcher.py compile-kernels \
  --target ascend \
  --device a2 \
  --output-root .tmp/tilelang_debug \
  --kernels split_qkv_rmsnorm_mrope \
  --force
```

Use `a3` or `a5` instead of `a2` when targeting those platforms. The command compiles the registered specializations of the selected kernel.

Inspect:

- `.tmp/tilelang_debug/targets/ascend/split_qkv_rmsnorm_mrope/hs256_rd64_nt16_qh16_kvh4_bf16/split_qkv_rmsnorm_mrope_hs256_rd64_nt16_qh16_kvh4_bf16_kernel.cpp` for generated Ascend-C;
- `.tmp/tilelang_debug/targets/ascend/split_qkv_rmsnorm_mrope/registry.inc` for runtime dispatch types, entries, and the exported ABI;
- `.tmp/tilelang_debug/targets/ascend/split_qkv_rmsnorm_mrope/manifest.json` for object paths and the complete variant record.

When comparing code generation, save the generated source before editing the DSL, regenerate with `--force`, and compare the two sources. Keep debug output separate from the main build directory.

## 5. Wire the C++ Wrapper

Declare the public API in `xllm/core/kernels/npu/tilelang/tilelang_ops_api.h`. The wrapper includes its generated registry through the CMake-provided macro:

```cpp
#ifndef XLLM_TL_SPLIT_QKV_RMSNORM_MROPE_REGISTRY_INC
#error "XLLM_TL_SPLIT_QKV_RMSNORM_MROPE_REGISTRY_INC is not defined"
#endif

#include XLLM_TL_SPLIT_QKV_RMSNORM_MROPE_REGISTRY_INC
```

The generated registry owns specialization types, kernel function types, factories, lookups, and available variant names. Use `make_split_qkv_rmsnorm_mrope_specialization(...)` and `find_split_qkv_rmsnorm_mrope_kernel_entry(...)`; do not duplicate those definitions manually. Use the shared `to_tilelang_dtype(...)` helper for dtype conversion.

The wrapper owns input checks, selection of a supported specialization, output allocation, the NPU stream, and the launch. Preserve the ABI argument order generated from the DSL. Unexpected execution failures should propagate through the established runtime failure contract.

Register the wrapper in `xllm/core/kernels/npu/tilelang/CMakeLists.txt`:

```cmake
tilelang_register_runtime_kernel(
  NAME split_qkv_rmsnorm_mrope
  WRAPPER_SRCS split_qkv_rmsnorm_mrope_wrapper.cpp
)
```

CMake consumes `manifest.json`, links the compiled objects, and defines the registry include macro. Register a production caller as well; a descriptor and wrapper alone do not establish a runtime execution path.

## 6. Validate

Start with syntax checks:

```bash
python -m py_compile \
  xllm/python/kernels_npu/tilelang/split_qkv_rmsnorm_mrope.py \
  xllm/compiler/tilelang/targets/ascend/aot/split_qkv_rmsnorm_mrope.py
```

For a direct source export and Python reference check, use module execution:

```bash
cd xllm
PYTHONPATH="$PWD:$PWD/..:$PWD/../xllm-kernel/python" \
  python -m compiler.tilelang.targets.ascend.aot.split_qkv_rmsnorm_mrope \
  --output ../.tmp/split_qkv_rmsnorm_mrope.cpp --ref-head-configs 16:4
```

Pass `--skip-ref-check` for source generation without executing the NPU reference suite. Ensure the output directory exists.

Build and install from the repository root, then run the focused wrapper test:

```bash
python setup.py install --device npu
python setup.py test --test-name split_qkv_rmsnorm_mrope_wrapper_test --device npu
```

Check that the selected NPU is idle before running device tests. Cover supported shapes, precision, and runtime dispatch behavior through production entry points. After editing C++ files, apply clang-format 20.1.6 with the repository `.clang-format`.

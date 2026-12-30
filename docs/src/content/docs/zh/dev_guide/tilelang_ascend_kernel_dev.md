---
title: "Ascend NPU 上的 TileLang Kernel 开发"
---

本文使用生产路径中的 `split_qkv_rmsnorm_mrope` 介绍 Ascend TileLang AOT 开发方式。构建和测试命令应在 NPU 容器内、仓库根目录执行。

## 1. 定位实现

实现分为四层：

| 层次 | 文件 |
| --- | --- |
| 共享 TileLang DSL | `xllm-kernel/python/xllm_kernel/ops/positional_encoding/_tilelang/_mrope_tilelang.py` |
| AOT 设置和 Python 精度验证 | `xllm/python/kernels_npu/tilelang/split_qkv_rmsnorm_mrope.py` |
| AOT 描述 | `xllm/compiler/tilelang/targets/ascend/aot/split_qkv_rmsnorm_mrope.py` |
| C++ runtime wrapper | `xllm/core/kernels/npu/tilelang/split_qkv_rmsnorm_mrope_wrapper.cpp` |

`xllm_kernel.ops.positional_encoding.tilelang` 中的 Python runtime adapter 使用 JIT 编译，xLLM C++ runtime 使用 AOT 目标文件和生成的 registry。两条路径共享 DSL，但构建流程不同。

原有的 `rope`、`shared_linear_state_indices`、`fused_sigmoid_gating_delta_rule` 和 `chunk_gated_delta_rule_fwd_h` AOT 实现已移除。新增 kernel 或 specialization 时，应参考仍在使用的描述文件。

## 2. 确定修改范围

如果 kernel、wrapper ABI 和 runtime dispatch 字段不变，只增加编译参数组合，则新增 **specialization**：修改 `SPECIALIZATIONS` 并重新生成 registry。

如果引入新的算子，则新增 **kernel**：先实现 DSL 和 AOT 描述，生成 registry，再添加 wrapper 和 CMake 注册。

先实现并验证 Python kernel，再编写 C++ dispatch。精度和支持的形状应在负责该契约的边界验证。Wrapper 应传递现有 tensor 存储的指针，所需布局由 kernel 或调用者处理。

## 3. 定义 AOT 描述

描述类继承 `TilelangKernel`，使用 `@register_kernel`，并声明：

- `DISPATCH_SCHEMA`：runtime dispatch 使用的带类型字段；
- `SPECIALIZATIONS`：编译参数组合，每项包含唯一的 `variant_key`；
- `generate_source(...)`：将 DSL 降低为 Ascend-C 源码；
- `DEPENDENCY_MODULES`：源码变化时需要使构建缓存失效的依赖模块。

`split_qkv_rmsnorm_mrope` 的 dispatch 字段是 `head_size`、`rope_dim`、`num_tokens`、`num_q_heads`、`num_kv_heads` 和 `dtype`，variant 名称如 `hs256_rd64_nt16_qh16_kvh4_bf16`。将共享 DSL、mRoPE 形状配置、AOT 设置及工具模块都列入 `DEPENDENCY_MODULES`。

当前 lowering 的核心调用如下：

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

扩展时沿用现有描述文件的导入和校验。Runtime ABI 必须与 lowering 对齐：每个 runtime 参数都应参与 kernel 计算，否则应从接口移除。

编译期 dispatch 字段与 runtime 维度职责不同。Wrapper 根据编译时支持的 token 数选择启动配置，并在运行时向 kernel 传入实际 token 数。修改这些值前，应同时检查描述文件和 wrapper。

## 4. 生成并检查产物

构建镜像需要提供完整的 TileLang Ascend 安装。Launcher 默认查找已安装的包；只有选择另一套完整安装时才设置 `TL_ROOT`。

使用独立目录生成调试产物：

```bash
python xllm/compiler/tilelang_launcher.py compile-kernels \
  --target ascend \
  --device a2 \
  --output-root .tmp/tilelang_debug \
  --kernels split_qkv_rmsnorm_mrope \
  --force
```

目标平台是 `a3` 或 `a5` 时相应替换 `a2`。此命令编译所选 kernel 已注册的 specialization。

重点检查：

- `.tmp/tilelang_debug/targets/ascend/split_qkv_rmsnorm_mrope/hs256_rd64_nt16_qh16_kvh4_bf16/split_qkv_rmsnorm_mrope_hs256_rd64_nt16_qh16_kvh4_bf16_kernel.cpp`：生成的 Ascend-C 源码；
- `.tmp/tilelang_debug/targets/ascend/split_qkv_rmsnorm_mrope/registry.inc`：runtime dispatch 类型、条目及导出 ABI；
- `.tmp/tilelang_debug/targets/ascend/split_qkv_rmsnorm_mrope/manifest.json`：目标文件路径和完整 variant 记录。

比较代码生成结果时，先保存修改前的源码，修改 DSL 后用 `--force` 重新生成，再比较两份源码。调试产物应与主构建目录分开。

## 5. 接入 C++ Wrapper

在 `xllm/core/kernels/npu/tilelang/tilelang_ops_api.h` 声明公开接口。Wrapper 通过 CMake 定义的宏包含生成的 registry：

```cpp
#ifndef XLLM_TL_SPLIT_QKV_RMSNORM_MROPE_REGISTRY_INC
#error "XLLM_TL_SPLIT_QKV_RMSNORM_MROPE_REGISTRY_INC is not defined"
#endif

#include XLLM_TL_SPLIT_QKV_RMSNORM_MROPE_REGISTRY_INC
```

Specialization 类型、kernel 函数类型、构造函数、查找函数和可用 variant 名称由 registry 生成。使用 `make_split_qkv_rmsnorm_mrope_specialization(...)` 和 `find_split_qkv_rmsnorm_mrope_kernel_entry(...)`，不要手写重复定义。Dtype 转换使用共享的 `to_tilelang_dtype(...)`。

Wrapper 负责输入检查、选择支持的 specialization、分配输出、获取 NPU stream 和发起 launch。参数顺序必须与 DSL 生成的 ABI 一致。执行阶段的意外失败应遵循现有 runtime 的失败处理契约。

在 `xllm/core/kernels/npu/tilelang/CMakeLists.txt` 注册 wrapper：

```cmake
tilelang_register_runtime_kernel(
  NAME split_qkv_rmsnorm_mrope
  WRAPPER_SRCS split_qkv_rmsnorm_mrope_wrapper.cpp
)
```

CMake 读取 `manifest.json`、链接目标文件并定义 registry include 宏。还应接入生产调用者；仅有描述文件和 wrapper 不代表已有 runtime 执行路径。

## 6. 验证

先检查语法：

```bash
python -m py_compile \
  xllm/python/kernels_npu/tilelang/split_qkv_rmsnorm_mrope.py \
  xllm/compiler/tilelang/targets/ascend/aot/split_qkv_rmsnorm_mrope.py
```

直接导出源码并运行 Python 精度验证时，使用模块方式执行：

```bash
cd xllm
PYTHONPATH="$PWD:$PWD/..:$PWD/../xllm-kernel/python" \
  python -m compiler.tilelang.targets.ascend.aot.split_qkv_rmsnorm_mrope \
  --output ../.tmp/split_qkv_rmsnorm_mrope.cpp --ref-head-configs 16:4
```

只生成源码而不执行 NPU 精度验证时，传入 `--skip-ref-check`。执行前确保输出目录存在。

回到仓库根目录构建安装，然后运行对应 wrapper 测试：

```bash
python setup.py install --device npu
python setup.py test --test-name split_qkv_rmsnorm_mrope_wrapper_test --device npu
```

执行设备测试前先确认所选 NPU 空闲。测试应通过生产入口覆盖支持的形状、精度和 runtime dispatch 行为。修改 C++ 文件后，使用仓库 `.clang-format` 和 clang-format 20.1.6 格式化。

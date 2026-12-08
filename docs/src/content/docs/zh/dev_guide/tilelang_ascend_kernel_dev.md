---
title: "Ascend NPU 上的 TileLang Kernel 开发"
---

本文使用生产路径中的 `fused_gdn_gating` 介绍 Ascend TileLang AOT 开发方式。构建和测试命令应在 NPU 容器内、仓库根目录执行。

## 1. 定位实现

实现分为四层：

| 层次 | 文件 |
| --- | --- |
| 共享 TileLang DSL | `xllm-kernel/python/xllm_kernel/ops/attention/gdn/_tilelang/_fused_gdn_gating.py` |
| AOT 设置和 Python 精度验证 | `xllm/python/kernels_npu/tilelang/fused_gdn_gating.py` |
| AOT 描述 | `xllm/compiler/tilelang/targets/ascend/aot/fused_gdn_gating.py` |
| C++ runtime wrapper | `xllm/core/kernels/npu/tilelang/fused_gdn_gating_wrapper.cpp` |

`xllm_kernel.ops.attention.gdn.tilelang` 中的 Python runtime adapter 使用 JIT 编译，xLLM C++ runtime 使用 AOT 目标文件和生成的 registry。两条路径共享 DSL，但构建流程不同。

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

`fused_gdn_gating` 的 dispatch 字段是 `batch_size`、`num_heads` 和 `dtype`，variant 名称如 `bs2_nh32_bf16`。描述文件同时导入共享 DSL 和仓库内的 AOT 设置，两者都应列入 `DEPENDENCY_MODULES`。

当前 lowering 的核心调用如下：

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

扩展时沿用现有描述文件的导入和校验。Runtime ABI 必须与 lowering 对齐：每个 runtime 参数都应参与 kernel 计算，否则应从接口移除。

编译期 dispatch 字段与 runtime 维度职责不同。这个 kernel 根据已编译的 batch-size specialization 选择 launch 配置，同时在 runtime 传入实际 batch 长度。修改这些值前，应同时检查描述文件和 wrapper。

## 4. 生成并检查产物

构建镜像需要提供完整的 TileLang Ascend 安装。Launcher 默认查找已安装的包；只有选择另一套完整安装时才设置 `TL_ROOT`。

使用独立目录生成调试产物：

```bash
python xllm/compiler/tilelang_launcher.py compile-kernels \
  --target ascend \
  --device a2 \
  --output-root .tmp/tilelang_debug \
  --kernels fused_gdn_gating \
  --force
```

目标平台是 `a3` 或 `a5` 时相应替换 `a2`。此命令编译所选 kernel 已注册的 specialization。

重点检查：

- `.tmp/tilelang_debug/targets/ascend/fused_gdn_gating/bs2_nh32_bf16/fused_gdn_gating_bs2_nh32_bf16_kernel.cpp`：生成的 Ascend-C 源码；
- `.tmp/tilelang_debug/targets/ascend/fused_gdn_gating/registry.inc`：runtime dispatch 类型、条目及导出 ABI；
- `.tmp/tilelang_debug/targets/ascend/fused_gdn_gating/manifest.json`：目标文件路径和完整 variant 记录。

比较代码生成结果时，先保存修改前的源码，修改 DSL 后用 `--force` 重新生成，再比较两份源码。调试产物应与主构建目录分开。

## 5. 接入 C++ Wrapper

在 `xllm/core/kernels/npu/tilelang/tilelang_ops_api.h` 声明公开接口。Wrapper 通过 CMake 定义的宏包含生成的 registry：

```cpp
#ifndef XLLM_TL_FUSED_GDN_GATING_REGISTRY_INC
#error "XLLM_TL_FUSED_GDN_GATING_REGISTRY_INC is not defined"
#endif

#include XLLM_TL_FUSED_GDN_GATING_REGISTRY_INC
```

Specialization 类型、kernel 函数类型、构造函数、查找函数和可用 variant 名称由 registry 生成。使用 `make_fused_gdn_gating_specialization(...)` 和 `find_fused_gdn_gating_kernel_entry(...)`，不要手写重复定义。Dtype 转换使用共享的 `to_tilelang_dtype(...)`。

Wrapper 负责输入检查、选择支持的 specialization、分配输出、获取 NPU stream 和发起 launch。参数顺序必须与 DSL 生成的 ABI 一致。执行阶段的意外失败应遵循现有 runtime 的失败处理契约。

在 `xllm/core/kernels/npu/tilelang/CMakeLists.txt` 注册 wrapper：

```cmake
tilelang_register_runtime_kernel(
  NAME fused_gdn_gating
  WRAPPER_SRCS fused_gdn_gating_wrapper.cpp
)
```

CMake 读取 `manifest.json`、链接目标文件并定义 registry include 宏。还应接入生产调用者；仅有描述文件和 wrapper 不代表已有 runtime 执行路径。

## 6. 验证

先检查语法：

```bash
python -m py_compile \
  xllm/python/kernels_npu/tilelang/fused_gdn_gating.py \
  xllm/compiler/tilelang/targets/ascend/aot/fused_gdn_gating.py
```

直接导出源码并运行 Python 精度验证时，使用模块方式执行：

```bash
cd xllm
PYTHONPATH="$PWD:$PWD/..:$PWD/../xllm-kernel/python" \
  python -m compiler.tilelang.targets.ascend.aot.fused_gdn_gating \
  --output ../.tmp/fused_gdn_gating.cpp --ref-num-heads-list 16 32 48 64 128
```

只生成源码而不执行 NPU 精度验证时，传入 `--skip-ref-check`。执行前确保输出目录存在。

回到仓库根目录构建安装，然后运行对应 wrapper 测试：

```bash
python setup.py install --device npu
python setup.py test --test-name fused_gdn_gating_wrapper_test --device npu
```

执行设备测试前先确认所选 NPU 空闲。测试应通过生产入口覆盖支持的形状、精度和 runtime dispatch 行为。修改 C++ 文件后，使用仓库 `.clang-format` 和 clang-format 20.1.6 格式化。

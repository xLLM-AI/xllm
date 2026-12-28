<!--
Copyright 2026 The xLLM Authors.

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

# xLLM Python 包

[English](README.md) | [简体中文](README_zh.md)

Python 执行器将模型语义与硬件执行分离，保持单向依赖：

```text
models  ->  layers  ->  xllm_kernel
        model_executor 协调执行
        distributed 负责并行通信
```

## 包职责

### `models/`

负责模型结构、配置解析、权重加载和前向计算的组合。模型使用 layer 和逻辑算子描述网络。

### `layers/`

提供可复用的神经网络层，并管理参数。简单 layer 直接调用 `xllm_kernel` 提供的算子。
当不同设备需要不同的算子边界、参数布局、持久工作区或计算图生命周期时，复杂模型可以
分别实现 `layers/<device>/<model>/`。

Qwen3.5 是这种组织方式的示例：共用模型入口，在构造时一次性选择 CUDA 或 NPU 的
decoder layer 实现。后端选择不能进入前向计算的热路径，各平台的 layer 包也不能互相导入。

### 设备算子与运行时绑定

模型和层使用 `import xllm_kernel`，运行时初始化后即可调用
`xllm_kernel.rms_norm(hidden, weight, eps)` 等算子。worker 在启动时选择设备实现。

| 设备 | 后端模块 | 源码位置 |
| --- | --- | --- |
| NPU | `xllm_kernel.npu` | `xllm-kernel/python/xllm_kernel/ops/`、`xllm-kernel/csrc/npu/` |
| CUDA | `xllm.python.kernels_cuda` | `xllm/python/kernels_cuda/` |

NPU 算子按算子族组织。公共模块声明契约，启动时按设备和依赖选择实现。
`xllm_kernel.npu` 汇总模型使用的入口。模型专属代码也可从 `xllm_kernel.ops`
下的公开模块导入算子。`setup.py` 把 `xllm_kernel` 和 xLLM 一起打包。

执行器持有前向上下文、图工作区、通信组和注意力缓存。算子只接收执行所需的参数。
当 KV 长度保存在设备上时，执行器为每次前向创建一个
`xllm_kernel.ops.attention.fia.paged.PagedFIA`，传入物理页表、长度、
`causal`、`sliding_window` 和图执行资源。算子包负责滑窗选页、构造并跨层复用掩码，
在任务捕获前将掩码传给 FIA。

### DSL 与 AOT 的依赖关系

NPU 的 TileLang 与 Triton 源码位于各算子族中。例如，`pack_uniform_decode_tokens`
的 AOT 适配器复用 `xllm_kernel.ops.speculative._tilelang` 下的程序构造器。
`xllm/compiler/tilelang/targets/ascend/aot/` 中的描述文件负责特化、
调度字段和导出 ABI。`xllm/core/kernels/npu/tilelang/` 中的 C++ 封装调用编译产物。
构建工具直接导入 DSL，无需启动模型执行器或加载原生扩展。

### 各平台的 kernel API

每个后端在 `__all__` 中声明自己支持的函数。算子包在准备完成后把当前后端的函数
导出到 `xllm_kernel`。不同设备可以提供不同的函数集合。

已有的未实现函数如果通过明确的 `NotImplementedError` 提供诊断，可以保留；新增算子
不需要在其他平台添加对应的占位实现。`model_platform_support.py` 记录模型与平台的
支持关系，registry 在导入模型实现前拒绝不支持的组合。

语义相似的算子在不同平台上可以使用不同的公开函数、Torch schema、融合边界、参数和
模型层组合。各平台的测试定义自己的 kernel 契约，不应仅为让共享复杂 layer 通过编译，
就添加模仿其他平台接口的适配层。

### `distributed/`

负责并行进程组、拓扑和集合通信。共享调度逻辑选择 `cuda/` 和 `npu/` 中的平台专属通信实现。

### `model_executor/`

负责执行协调，包括 eager 或计算图 runner、前向上下文、attention 后端配置、cache 绑定和生命周期。

## 导入与初始化

`import xllm` 和 `import xllm.python` 不会加载原生扩展，也不会初始化 kernels。
原生算子注册、Python runtime 初始化、模型构造是不同的阶段：

| 入口 | 原生代码何时可用 | Python kernels 何时初始化 |
| --- | --- | --- |
| `setup.py` / AOT 编译 | 编译期间不加载扩展 | 不初始化 |
| xLLM server 使用 embedded Python | 宿主先提供原生算子，再由 `ensure_python_interpreter()` 初始化 Python | `ensure_python_interpreter()` 调用 `initialize_runtime()` |
| 通过 pytest 运行 `tests/python` | `conftest.py` 的公共初始化在收集测试前加载 `xllm_export` | `conftest.py` 随后调用 `initialize_runtime()` |
| Python 离线推理 API（`xllm.LLM`） | `_load_public_api()` 在准备 API 时加载 `xllm_export`，早于引擎构造 | 选择 Python 模型执行器时，由 worker 调用 `initialize_runtime()` |

加载扩展让 Python 进程能够使用 xLLM 的 C++ 引擎和算子，由离线 API 和测试公共准备负责。
server 启动时已经具备原生代码，随后才嵌入 Python；构建流程则导入 DSL 源码以生成
原生代码。这两种情况下的包导入都不需要加载独立扩展。

扩展加载后，原生算子可用。`initialize_runtime()` 随后初始化平台 Python kernels，
它本身不加载原生库。各入口负责安排下述执行顺序。

### 公共 runtime 初始化

注册原生算子并初始化设备后，worker 调用 `initialize_runtime()`。
在 NPU 上，`xllm_kernel.initialize_model_ops()` 按照 `xllm_kernel._model_ops` 中的清单准备算子。
在 CUDA 上，worker 加载原有的 `xllm.python.kernels_cuda`，该模块只随 CUDA wheel 分发。
两条路径都通过 `xllm_kernel.bind_model_ops()` 把公开函数导出到 `xllm_kernel`，每个解释器只绑定一次。
模型加载、权重准备和进程组初始化由各自的运行时组件完成。

### 构建阶段的 AOT 编译

`setup.py` 在 C++ 构建前运行 TileLang AOT 编译。例如 `pack_uniform_decode_tokens` 描述文件直接导入
`xllm_kernel.ops.speculative._tilelang._pack_uniform_decode_tokens`。导入父包不会触发设备初始化。
随后构建算子扩展和引擎，打包 Python 模块与设备资源。

### xLLM server 使用 embedded Python

xLLM server 选择 Python 模型实现后，`PyCausalLM` 调用 `ensure_python_interpreter()`。
该函数确保原生算子注册代码被保留在链接产物中，按需创建解释器，设置包搜索路径，导入
`xllm.python`，并在构造模型前调用 `initialize_runtime()`。如果解释器已存在，则复用它。
NPU 新建解释器时，还会在 runtime 初始化前执行已有的 `_npu_bootstrap` 适配逻辑。

worker 通过自身链接的代码提供原生算子，因此这条路径不需要独立的 `xllm_export` 扩展。
`--python_model_path` 指定包含 `xllm` 包的目录；参数为空时读取
`XLLM_PYTHON_MODEL_PATH`。两者均未设置时，使用正常的 Python 包搜索路径。

### Python 测试

构建完成后，从 checkout 根目录直接运行测试：

```bash
python -m pytest tests/python/test_model_executor.py
```

pytest 在收集测试模块前自动加载 `tests/python/conftest.py`。它先加载 `xllm_export`，
再调用 `initialize_runtime()`，因此测试可以正常导入模型、layer 和 kernel 模块。
测试文件无需重复执行这些步骤。直接运行 pytest 不会自动构建扩展。

通过 `python setup.py test --test-name python_tests` 运行 NPU Python 测试集合。
各文件对应的构建目标都依赖 `xllm_export`；CTest 为每个文件启动独立的 pytest 进程，
使用同一份 `conftest.py`。

### Python 离线推理 API

此模式通过 `xllm.LLM` 等公开 Python API 调用 C++ 引擎：

```text
from xllm import LLM
  -> 加载 xllm_export -> 导入 Python API 包装层
LLM(...)
  -> 构造 Options -> 调用 C++ LLMMaster / VLMMaster -> 创建模型 worker
```

在 API 初始化阶段，`_load_public_api()` 先加载扩展，再导入 Python API 包装层。
这发生在引擎或模型构造之前，并不初始化 Python 模型 runtime。C++ 引擎可以使用原生模型，
也可以使用 Python 模型。选择 Python 模型后，会进入前述 embedded 初始化链路；
API 调用者无需自行调用 `initialize_runtime()`。
worker 进程可能创建自己的解释器，而非复用 API 调用者的解释器。

### 源码 checkout 与已安装的 wheel

加载 `xllm_export` 时，源码 checkout 使用自身标准 `build/` 目录中与当前 Python
解释器和平台匹配的产物。缺少产物会报错，无需向源码包复制或链接扩展。
已安装的 wheel 从自己的包目录加载扩展。要使用 wheel，应从源码树外运行，并确保
`sys.path` 中源码根目录没有排在安装位置之前。

扩展加载后，会在当前进程中复用。重新构建磁盘上的扩展不会替换进程中已经加载的代码，
需要启动新进程才能使用新构建。

当 `--python_model_path` 指向 checkout 根目录时，重启服务即可使用 Python 模型和
layer 的修改。修改 C++ 或编译为原生 AOT 产物的 Python DSL kernel 后，需要重新构建对应产物。

## 新增算子

1. 在 `xllm-kernel/python/xllm_kernel/ops/` 对应算子族声明 NPU 契约并注册实现。
   在 `xllm_kernel._model_ops` 中加入算子。需要从包顶层调用时，更新 `xllm_kernel.npu` 的导出。
2. Python 使用的 NPU 原生实现放在 `xllm-kernel/csrc/npu/`，其中 ACLNN 封装放在 `aclnn/` 子目录。
   按使用方更新 CMake 和 `xllm-kernel/setup.py`。
   仅供 LibTorch 组图的算子与 AOT 封装留在 `xllm/core/kernels/npu/`。
   AOT 描述文件直接复用 DSL。Torch schema 要准确声明输入修改和输出别名。
3. 在 `xllm-kernel/test/npu/` 验证数值、状态修改和图回放，在 `tests/python/` 验证模型接入。
   设备支持范围变化时更新 `model_platform_support.py`。

## 新增平台

1. 在 `xllm-kernel/python/xllm_kernel/platform.py` 中扩展 `PlatformEnum` 和
   `_torch_device_type()`，让 `Platform` 能够识别目标设备。
2. 在 `xllm_kernel.ops` 中注册目标设备的实现，按模型需要组织导出，保持平台依赖相互独立。
3. 在 worker 启动时准备设备算子，将后端模块传给 `xllm_kernel.bind_model_ops()`。
4. 用 `python setup.py build --device <device>` 检查安装包内容。功能测试通过后，
   在 `model_platform_support.py` 中标记模型支持该平台。

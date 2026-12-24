---
title: "DiT 架构与能力矩阵"
---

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

昇腾上的扩散模型服务位于 [`xllm-omni`](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni)。C++ 负责服务、调度和分布式执行，Python 负责模型 pipeline。
部署与请求示例见[模型指南](/zh/cookbook/diffusion_models/)，参数定义见[命令行参考](/zh/cli_reference/)。
下方的能力矩阵按模型族列出源码中已接入的功能。

## 编译与启动

NPU wheel 按 `xllm-kernel → xllm → xllm-omni` 的顺序构建。
[`setup.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/setup.py) 将 `xllm_omni`、`xllm` 和 `xllm_kernel` 作为同一个 wheel 中的三个顶层包安装。
`xllm_omni` 包含启动模块、`python/dit`、`libxllm_omni.so` 和 `include/xllm-omni/proto/`。Python 代码从 `xllm_omni.python.dit` 导入扩散流水线。
服务端、Python 扩展、独立启动的 worker 和 Omni 都链接 `xllm/libxllm_core.so`，共享注册表、命令行参数和通用 worker 协议。
Omni 将全部扩散模型协议编译进 `libxllm_omni.so`，包括图像和视频接口、DiT 执行消息和 Cache-DiT 参数。

顶层 CMake 在各平台上都会加载 `xllm-omni` 目录。Omni 只在 NPU 构建中注册原生目标和测试。
单独构建 `xllm` 目标时，不会生成 DiT 协议代码，也不会编译 Omni 动态库。

所有模型都使用 `xllm serve`。启动扩散模型时省略 `--backend`，保留 `--model_impl=python`。
运行 `xllm serve <模型路径> --help` 可查看该模型的参数。

[统一启动入口](https://github.com/xLLM-AI/xllm/blob/main/launch_server.py) 在创建进程前调用
[Omni 启动模块](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/entrypoints/launch_server.py) 识别模型。
它先读取 `model_index.json`，文件不存在时再读取 `modular_model_index.json`，
按 `_class_name` 匹配已注册的 pipeline。识别已知类型无需 `_diffusers_version`。
只有扩散模型的各个 rank 会通过 Python 绑定加载 `libxllm_omni.so` 并运行 C++ 服务。
LLM 和 VLM 由原生 `xllm` 程序处理。

`XllmOmniServer` 在服务端口上注册 [`xllm.proto.XllmOmniAPIService`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/proto/xllm_omni_service.proto)。
原生 brpc 客户端需要重新生成 stub，改用新服务的 `ImageGeneration` 和 `VideoGeneration` 方法。
HTTP 客户端继续使用 `/v1/image/generation`、`/v1/video/generation`、`/v1/videos` 和各视频任务路径。
主服务继续提供 `/v1/models` 和管理接口。`xllm-service` 只需使用主库的协议文件即可编译 `XllmAPIService` 客户端。

[DiT 内部服务](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/proto/dit.proto) 复用原有的 worker 和主节点端口。
`DiTWorker.ExecuteDITModel` 与健康检查、模型初始化共用 worker 连接。
`DiTCollective.Checkpoint` 与 `Collective.Sync` 共用主节点端口，负责上报进度和检查取消状态。
升级时请同步更新主节点和 worker。

| 环节 | 职责 |
| --- | --- |
| 服务入口 | [`xllm_omni.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/entrypoints/xllm_omni.cpp) 初始化扩散配置和 `DiTMaster`。主节点上的 [`XllmOmniServer`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/server/xllm_omni_server.cpp) 注册图像、视频和通用控制接口。 |
| 配置 | [`DiTConfig`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/config/dit_config.h) 管理扩散模型专用参数。[`DiTMaster`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/distributed_runtime/dit_master.cpp) 结合通用运行参数校验模型策略，启动调度器和引擎。 |
| 分布式执行 | [`DiTEngine`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/distributed_runtime/dit_engine.cpp) 向分布式 worker 管理器提供 DiT worker 服务，以及处理进度和取消请求的 collective 服务。 |
| 权重 | [`DiTModelLoader`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model_loader/dit_model_loader.cpp) 优先读取 `model_index.json`，文件不存在时读取 `modular_model_index.json`，再加载各组件配置。索引中声明的组件即使跳过权重加载，也可能需要存在对应的目录。 |
| 模型构造 | [`DiTWorker::init_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/runtime/dit_worker.cpp) 创建临时的 [`DiTModelContext`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model_context/dit_model_context.h)。[`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/runtime/py_dit_model.cpp) 解析 Python pipeline 并按需加载组件。 |

## 请求与执行调用链

```text
DiTAPIService → DiTRequestParams → DiTMaster → DiTScheduler
  → DiTBatch → DiTForwardInputBuilder → DiTEngine → DiTWorkerTransport
  → DiTWorkerService → DiTWorker → PyDiTModel → Python pipeline
      conditioning → denoising → VAE decoding → DiTForwardOutput
  → DiTBatch → DiTRequest::generate_output() → HTTP callback
```

1. [`DiTAPIService`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/api_service/dit_api_service.cpp) 注册图像和视频路由。请求层解码输入并执行[模型策略](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model/dit_model_policy.cpp)中的校验。
2. [`DiTScheduler`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/scheduler/dit_scheduler.cpp) 按生成参数和媒体、张量签名组批。[输入构造器](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/batch/dit_forward_input_builder.cpp) 保留命名张量及其参数。
3. [`DiTWorkerTransport`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/transport/dit_worker_transport.cpp) 在启用共享内存且容量足够时广播生成请求，其他情况使用 RPC。编码和释放命令通过 RPC 只发给持有对应条件数据的 worker 组。
4. [`DiTWorkerService`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/distributed_runtime/dit_worker_service.cpp) 在绑定设备的线程上执行模型。一次生成包含完整的去噪循环，支持进度检查点的 pipeline 可以在循环内响应取消请求。
5. [`DiTBatch`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/batch/dit_batch.cpp) 将输出分配给各请求。[`DiTRequest`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/request/dit_request.cpp) 准备媒体结果并交给响应回调。

## 状态归属与复用边界

| 状态 | 归属与生命周期 |
| --- | --- |
| 输入与结果 | 请求持有 [`DiTRequestState`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/request/dit_request_state.h)，通过[命名媒体与张量源](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/request/dit_input_sources.h) 传递形状、数据和参数。 |
| Batch | 调度器持有当前批次。Pipeline 在单次执行中管理中间张量、latent 和 timestep。 |
| 模型 | 每个 worker 持有自己的模型和[进程组](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/parallel_state/dit_parallel_args.cpp)。Python pipeline 跨请求复用已加载的组件。 |
| Python Cache-DiT | [`CacheDiTRuntime`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/cache_dit/runtime.py) 按请求管理 Wan I2V 和 MiniMax-H3 的缓存历史。Qwen-Image-Edit 和 Edit Plus 每步执行所有 transformer block。 |
| SP 填充 | [Qwen 图像 transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/qwen_image.py) 分别填充图像和文本序列，在联合注意力计算前移除填充。 |

## 模型能力矩阵

“已接入”表示链接源码中存在执行路径；“未接入”表示该实现没有连接相应能力，
不能通过全局开关或相关模型的支持自动获得。并行列指 diffusion transformer，
不包含文本编码器的并行能力。

| Pipeline 家族 / 源码 | 条件输入 | Transformer TP / SP | Laser / 稀疏 Attention | VAE 路径 |
| --- | --- | --- | --- | --- |
| [FLUX.1-dev、Fill 和 Control](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux.py) | CLIP 和 T5 或外部 embedding | 单卡 | 仅支持稠密注意力 | 图像 VAE |
| [FLUX.3 Image Klein](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux3.py) | Qwen3-VL 文本解码器 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/flux3.py) 仅支持 TP | 仅支持稠密注意力 | 图像 VAE |
| [FLUX.2-dev](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux2.py) | 外部提供的 Mistral 隐藏状态 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/flux2.py) 仅支持 TP | 仅支持稠密注意力 | 图像 VAE |
| [FLUX.2 Klein 4B / 9B](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux2.py) | DiT 进程内的 Qwen3 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/flux2.py) 仅支持 TP | 仅支持稠密注意力 | 图像 VAE |
| [Qwen-Image-Edit 和 Edit Plus](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/qwen_image_edit.py) | Qwen2.5-VL 或外部 embedding | Python [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/qwen_image.py) 支持 TP、SP | 仅支持稠密注意力 | 图像 VAE 支持分块，要求 `vae_size=1` |
| [Wan I2V](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/wan_i2v.py) | UMT5 或外部 embedding，Wan2.1 还使用 CLIP 图像特征 | Python [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/wan_i2v.py) 支持 TP、SP | 两个版本均可选 Laser，Wan2.1 还支持 RainFusion | 沿高度并行的视频 VAE |
| [MiniMax-H3](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/minimax_h3.py) | 外部 H3 embedding 和 token tags；不执行原始文本编码 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/minimax_h3.py) 已接入 TP、SP | 默认使用稠密注意力，FL2VA 可启用 Laser，指定 Ref2VA 配置可启用 RainFusion | 视频 VAE 支持空间切片并行，主进程解码音频 |

### 配置作用范围与约束

| 配置 | 真实作用范围与约束 |
| --- | --- |
| `tp_size`、`sp_size`、`cfg_size` | [`DiTParallelArgs`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/parallel_state/dit_parallel_args.cpp) 检查 `TP × SP × CFG × DP = world_size`；CFG 为 1 或 2。当前 DiT 结果收集假设 DP = 1，且模型必须实际使用相应组。Wan I2V、Qwen-Image-Edit 和 Edit Plus 均要求 `cfg_size=1` 和 `text_encoder_tp_size=1`。 |
| `vae_size`、`text_encoder_tp_size` | 在同一个 world 上建立子组，不额外乘入 world size；组大小须整除 world size。所选 VAE/编码器还必须实际使用该组。H3 不执行文本编码器。 |
| `dit_sp_communication_overlap` | 当 `--model_impl=python` 且 `sp_size > 1` 时，MiniMax-H3 和 Wan I2V 默认启用 SP 通信与计算重叠。对于 Wan，该优化仅适用于视频自注意力。启动服务时设置 `--dit_sp_communication_overlap=false` 可切换为同步 SP 通信。 |
| `dit_laser_attention_enabled` | Wan 视频自注意力和 H3 FL2VA 在去除 SP padding 后，有效 token 数达到 2,048 时可使用 [Laser](https://github.com/xLLM-AI/xllm/blob/main/xllm-kernel/python/xllm_kernel/ops/attention/laser/__init__.py)。H3 的 head dimension 上限为 128。Wan2.1 在满足稀疏注意力条件的步骤优先使用 RainFusion。 |
| `dit_sparse_attention_*` | 控制 [Wan2.1 I2V](/zh/cookbook/diffusion_models/wan/wan2_1/) 的 RainFusion。[Wan2.2 I2V](/zh/cookbook/diffusion_models/wan/wan2_2/) 要求使用稠密注意力。 |
| `dit_enable_vae_tiling`、`dit_vae_image_size` | 在 Qwen-Image-Edit 和 Edit Plus 中，前者启用 VAE 分块，后者设置每张参考图的目标像素面积。 |

### MiniMax-H3 的具体边界

MiniMax-H3 在昇腾上使用 `--model_impl=python`。
[模型策略](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model/dit_model_policy.cpp)
保留 checkpoint 中的模型类型，允许用户自定义 `--model_id`。
[`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/runtime/py_dit_model.cpp)
为 Python pipeline 提供进程组通信操作。
[媒体处理阶段](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/stages/minimax_h3_media.py)
负责预处理关键帧，并调用视频和音频 VAE 编码参考图像、视频和音频。

对于 `/v1/videos` 和 `/v1/videos/sync`，API 服务层的
[`VideoRequestAdapter`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/api_service/video_request_adapter.cpp)
将 JSON 或 multipart 输入交给 Python
[`VideoRequestProcessor`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/video_request.py)
解析，并在入队前按模型策略校验请求。入队后，`DiTRequestParams` 解码媒体，
适配器将 prompt embedding 或供 worker 共享编码器使用的输入写入请求。

每个视频使用一组 H3 prompt embedding 和 token tags。
`prepare_conditioning()` 在去噪前处理这些特征。
输入格式、并行配置和常驻权重下的可选 Cache-DiT 见
[H3 使用指南](/zh/cookbook/diffusion_models/minimax/minimax_h3/)。

[视频 VAE](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/vaes/minimax_h3_vae.py)
要求 `vae_size = world_size`。空间切片数达到进程组大小时，各 rank 分担解码，
聚合后由主进程融合重叠区域。切片数不足时，默认由主进程本地解码。

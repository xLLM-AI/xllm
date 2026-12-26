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

本指南介绍 C++ 扩散推理运行时，以及原生组图和 Python 组图的执行流程。部署与请求示例见
[模型使用文档](/zh/cookbook/diffusion_models/)，参数定义与默认值见
[CLI 参考](/zh/cli_reference/)。下列矩阵描述源码接入情况，不代表所有权重、
设备、batch size 和并行组合均已完成验证。

## 配置与模型初始化

| 边界 | 源码与职责 |
| --- | --- |
| 启动与配置 | [`xllm.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/xllm.cpp) 初始化配置、组装运行选项并创建 master。[`DiTConfig`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/config/dit_config.h) 管理 DiT 参数；[`ParallelConfig`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/config/parallel_config.h) 管理并行规模。 |
| Master 与 engine | [`DiTMaster`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/dit_master.cpp) 连接 engine、调度器和请求处理。[`DiTEngine::init_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/dit_engine.cpp) 通过已有 distributed worker manager 初始化 worker。 |
| 组件与权重 | [`DiTModelLoader`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model_loader/dit_model_loader.cpp) 读取 `model_index.json` 和各组件配置，组件 loader 随后转移给 pipeline 加载权重。即使 pipeline 不执行某个组件，索引声明的目录也可能仍须存在。 |
| 模型构造 | [`DiTWorkerImpl::init_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_worker_impl.cpp) 构建 `DiTModelContext`，调用 [`create_dit_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/model_registry.cpp)，加载权重、创建 `DiTExecutor`。worker 优先使用 checkpoint 中已注册的 DiT 类型，类型未识别时才使用配置中的 model ID。 |

模型和组件参数、并行组沿用现有
[`DiTModelContext`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model_context/dit_model_context.h)。
配置中存在某个字段，不等于所选模型会使用它；需要继续追踪到 pipeline、transformer
或算子中的读取位置。

## 请求与执行调用链

```text
HTTP service → DiTRequestParams → DiTMaster → DiTDynamicBatchScheduler
  → DiTBatch / DiTForwardInputBuilder → DiTEngine → worker RPC
  → DiTWorkerImpl → DiTExecutor → DiTModel → 模型 pipeline
      条件准备 → latent/timestep 准备 → 去噪循环
        → transformer blocks → attention / 通信 / 算子
      → VAE 解码 → DiTForwardOutput
  → DiTBatch → DiTRequest::generate_output() → HTTP 回调
```

| 步骤 | 接口与边界 |
| --- | --- |
| 接收请求 | [`xllm_server.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/server/xllm_server.cpp) 注册路由。以视频为例，[`VideoGenerationServiceImpl::process_async_impl()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/video_generation_service_impl.cpp) 构造 [`DiTRequestParams`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_request_params.cpp) 并绑定回调。请求层负责输入解码和请求校验；pipeline 内部还存在模型专用检查。 |
| 入队与组批 | `DiTMaster::handle_request()` 构造 `DiTRequestState` 并入队。[`DiTDynamicBatchScheduler::prepare_batch()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/dit_scheduler.cpp) 按生成参数及媒体/张量签名选择兼容请求。调度器允许组批，不代表具体 pipeline 支持该 batch size。 |
| 构造输入与分发 | [`DiTForwardInputBuilder`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/dit_forward_input_builder.cpp) 组装 `DiTModelParams`，保留命名张量及其参数。`DiTEngine::step()` 向 worker 分发原生 [`DiTForwardInput`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_forward_params.h)。输入 RPC 转换由 [`dit_forward_params.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_forward_params.cpp) 中的 `DiTForwardInput::to_proto()` / `from_proto()` 完成；[`worker_model_codec_dit.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/worker_model_codec_dit.cpp) 负责 worker 输出转换。 |
| 执行 | `DiTWorkerImpl::step()` 将输入移到设备，调用 [`DiTExecutor::forward()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_executor.cpp)。[`DiTModelImpl`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model/dit_model.h) 执行原生 pipeline。Qwen-Image-Edit、Edit Plus、Wan I2V 和 MiniMax-H3 通过 [`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/py_dit_model.cpp) 调用 Python pipeline。Worker 同步设备执行，仅由 driver 返回结果；当前结果通路假设 DP = 1。 |
| 完成请求 | [`DiTBatch::process_forward_output()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/dit_batch.cpp) 将结果分配给请求。调度器的异步响应处理器调用 [`DiTRequest::generate_output()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_request.cpp) 编码媒体，再触发 service 回调。 |

对图像/视频 pipeline，一次 worker forward 通常执行完整去噪循环和解码。
调度器不会在每个 diffusion timestep 重新选取请求。调度和响应阶段的取消检查，
也不代表支持在去噪循环内部中断；不能直接套用 LLM 逐 token 调度的理解。

## 状态归属与复用边界

| 状态 | 所有者与生命周期 |
| --- | --- |
| 请求输入、参数、回调与输出 | `DiTRequest` / [`DiTRequestState`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_request_state.h) 持有，生命周期随请求。媒体、张量及其参数沿用 [`DiTMediaSources` / `DiTTensorSources`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_input_sources.h) 表示。 |
| Batch 与 forward input | 调度器将请求选入 `DiTBatch`，builder 构造本次执行的 `DiTForwardInput`。Pipeline 在 forward 内管理局部 latent、timestep 和中间张量。 |
| 模型、executor 与权重 | `DiTWorkerImpl` 拥有模型和 executor；executor 引用模型。已注册的 pipeline 模块持有加载后的组件，可跨请求复用。 |
| 并行组 | 已有 parallel-state 初始化流程创建进程组，经 `DiTModelContext` 中的 `ParallelArgs` 传入。模型保存组指针，不需要另建 rank 映射。 |
| Python Cache-DiT | [`CacheDiTRuntime`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/cache_dit/runtime.py) 在 Wan I2V 和 MiniMax-H3 中按请求管理缓存历史。Qwen-Image-Edit 和 Edit Plus 每步都执行全部 Transformer 层。 |
| Qwen-Image-Edit 和 Edit Plus 的 SP 填充 | [Python Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/qwen_image.py) 分别填充图像序列和文本序列，在联合注意力计算前根据当前请求的原始序列长度移除填充。 |

新增请求数据优先复用 builder/RPC codec；新增 pipeline 复用 model registry 和组件
loader；张量分布复用并行线性层和 collective。

## 模型能力矩阵

“已接入”表示链接源码中存在执行路径；“未接入”表示该实现没有连接相应能力，
不能通过全局开关或相关模型的支持自动获得。并行列指 diffusion transformer，
不包含文本编码器的并行能力。

| Pipeline 家族 / 源码 | 条件输入 | Transformer TP / SP | Laser / 稀疏 Attention | VAE 路径 |
| --- | --- | --- | --- | --- |
| [FLUX.1-dev、Fill 和 Control](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/flux.py) | CLIP 和 T5 或外部 embedding | 单卡 | 仅支持稠密注意力 | 图像 VAE |
| [FLUX.2 Klein 4B / 9B](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/flux2.py) | DiT 进程内的 Qwen3 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/flux2.py) 仅支持 TP | 仅支持稠密注意力 | 图像 VAE |
| [FLUX.2-dev](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/flux2.py) | 外部提供的 Mistral 隐藏状态 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/flux2.py) 仅支持 TP | 仅支持稠密注意力 | 图像 VAE |
| [Qwen-Image-Edit 和 Edit Plus](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/qwen_image_edit.py) | Qwen2.5-VL 或外部 embedding | Python [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/qwen_image.py) 支持 TP、SP | 仅支持稠密注意力 | 图像 VAE 支持分块，要求 `vae_size=1` |
| [Wan I2V](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/wan_i2v.py) | UMT5 或外部 embedding，Wan2.1 还使用 CLIP 图像特征 | Python [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/wan_i2v.py) 支持 TP、SP | 两个版本均可选 Laser，Wan2.1 还支持 RainFusion | 沿高度并行的视频 VAE |
| [MiniMax-H3](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/minimax_h3.py) | 外部 H3 embedding 和 token tags；不执行原始文本编码 | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/minimax_h3.py) 已接入 TP、SP | 默认使用稠密注意力，FL2VA 可启用 Laser，指定 Ref2VA 配置可启用 RainFusion | 视频 VAE 支持空间切片并行，主进程解码音频 |

### 配置作用范围与约束

| 配置 | 真实作用范围与约束 |
| --- | --- |
| `tp_size`、`sp_size`、`cfg_size` | [`DiTMapping`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/parallel_state/dit_mapping.cpp) 检查 `TP × SP × CFG × DP = world_size`；CFG 为 1 或 2。当前 DiT 结果收集假设 DP = 1，且模型必须实际使用相应组。Wan I2V、Qwen-Image-Edit 和 Edit Plus 均要求 `cfg_size=1` 和 `text_encoder_tp_size=1`。 |
| `vae_size`、`text_encoder_tp_size` | 在同一个 world 上建立子组，不额外乘入 world size；组大小须整除 world size。所选 VAE/编码器还必须实际使用该组。H3 不执行文本编码器。 |
| `dit_sp_communication_overlap` | 当 `--model_impl=python` 且 `sp_size > 1` 时，MiniMax-H3 和 Wan I2V 默认启用 SP 通信与计算重叠。对于 Wan，该优化仅适用于视频自注意力。启动服务时设置 `--dit_sp_communication_overlap=false` 可切换为同步 SP 通信。 |
| `dit_laser_attention_enabled` | Wan 视频自注意力和 H3 FL2VA 在去除 SP padding 后，有效 token 数达到 2,048 时可使用 [Laser](https://github.com/xLLM-AI/xllm/blob/main/xllm-kernel/python/xllm_kernel/ops/attention/laser/__init__.py)。H3 的 head dimension 上限为 128。Wan2.1 在满足稀疏注意力条件的步骤优先使用 RainFusion。 |
| `dit_sparse_attention_*` | 控制 [Wan2.1 I2V](/zh/cookbook/diffusion_models/wan/wan2_1/) 的 RainFusion。[Wan2.2 I2V](/zh/cookbook/diffusion_models/wan/wan2_2/) 要求使用稠密注意力。 |
| `dit_enable_vae_tiling`、`dit_vae_image_size` | 在 Qwen-Image-Edit 和 Edit Plus 中，前者启用 VAE 分块，后者设置每张参考图的目标像素面积。 |

### MiniMax-H3 的具体边界

MiniMax-H3 在昇腾上使用 `--model_impl=python`。
[后端注册](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/npu_model_metadata.h)
保留 checkpoint 中的模型类型，允许用户自定义 `--model_id`。
[`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/py_dit_model.cpp)
为 Python pipeline 提供进程组通信操作。
[媒体处理阶段](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/stages/minimax_h3_media.py)
负责预处理关键帧，并调用视频和音频 VAE 编码参考图像、视频和音频。

对于 `/v1/videos` 和 `/v1/videos/sync`，API 服务层的
[`VideoRequestAdapter`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/video_request_adapter.cpp)
将 JSON 或 multipart 输入交给 Python
[`VideoRequestProcessor`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/video_request.py)
解析，并在入队前按模型策略校验请求。入队后，`DiTRequestParams` 解码媒体，
适配器将 prompt embedding 或供 worker 共享编码器使用的输入写入请求。

每个视频使用一组 H3 prompt embedding 和 token tags。
`prepare_conditioning()` 在去噪前处理这些特征。
输入格式、并行配置和常驻权重下的可选 Cache-DiT 见
[H3 使用指南](/zh/cookbook/diffusion_models/minimax/minimax_h3/)。

[视频 VAE](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/vaes/minimax_h3_vae.py)
要求 `vae_size = world_size`。空间切片数达到进程组大小时，各 rank 分担解码，
聚合后由主进程融合重叠区域。切片数不足时，默认由主进程本地解码。

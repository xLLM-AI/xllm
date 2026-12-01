---
title: "用户指南概览"
description: "部署与使用 xLLM：基础用法、调度与缓存特性，以及 xLLM Service 服务层。"
---

本部分介绍模型准备好之后如何运行 xLLM：启动在线与离线服务，通过 OpenAI 与
Anthropic 兼容接口调用，调优调度与缓存特性，并使用 xLLM Service 在集群内路由请求。

请先完成[快速开始](/zh/getting_started/quick_start/)，再按下面的页面继续。

## 基础用法

| 页面 | 内容 |
| --- | --- |
| [多机部署](/zh/basic_usage/multi_machine/) | 跨两台机器启动分布式部署。 |
| [在线服务](/zh/basic_usage/online_service/) | 启动服务并用 cURL 或 Python 客户端调用，包括流式输出。 |
| [OpenAI 兼容接口](/zh/basic_usage/openai_api/) | 用 OpenAI 客户端访问 `/v1/models`、`/v1/chat/completions`、`/v1/completions` 与 `/v1/embeddings`。 |
| [OpenAI 接口：视觉输入](/zh/basic_usage/openai_api_vision/) | 通过 `image_url` 内容片段向 VLM 提问图片。 |
| [OpenAI 接口：Embedding](/zh/basic_usage/openai_api_embeddings/) | 启动 pooling 模型并从 `/v1/embeddings` 获取向量。 |
| [Anthropic 兼容接口](/zh/basic_usage/anthropic_api/) | 向 Anthropic 客户端提供 `/v1/messages` 与 `/v1/messages/count_tokens`。 |
| [离线推理](/zh/basic_usage/offline_service/) | 运行批式 LLM、VLM 与 Embedding 生成的示例脚本。 |

## 高级功能

调度、缓存与通信优化。每个页面说明特性行为、启用参数以及支持的硬件。

| 特性 | 说明 |
| --- | --- |
| [异步调度](/zh/features/async_schedule/) | 在第 `i` 步设备计算时并行完成第 `i+1` 步的 CPU 调度。 |
| [多流并行](/zh/features/multi_streams/) | 将 batch 拆成多个微批，让一个微批的通信与另一个微批的计算重叠。 |
| [ChunkedPrefill调度器](/zh/features/chunked_scheduler/) | 将长 prompt 切分为多个 chunk，降低 prefill 延迟。 |
| [PD分离](/zh/features/disagg_pd/) | Prefill 与 Decode 分别部署在独立实例上，降低 TTFT 与 TPOT。 |
| [Prefix Cache 优化](/zh/features/prefix_cache/) | 基于哈希匹配与 LRU 淘汰复用相同前缀。 |
| [全局多级 KV Cache](/zh/features/global_kvcache/) | 将前缀缓存扩展到 Host 内存与 Mooncake Store，支持长上下文与跨实例复用。 |
| [KV Cache 与模型权重的虚拟内存](/zh/features/virtual_memory/) | 在 NPU 上为 KV Cache 与模型权重启用虚拟内存管理。 |
| [EP并行](/zh/features/moe_params/) | 通过专家并行部署 DeepSeek-R1 671B 等大规模 MoE 模型。 |
| [MoE负载均衡（EPLB）](/zh/features/eplb/) | 为热点专家创建副本并在运行中重新均衡，不改变路由结果。 |
| [MTP投机推理](/zh/features/mtp/) | 使用多 token 预测头生成 draft token，提升生成吞吐。 |
| [Graph Mode](/zh/features/graph_mode/) | 预捕获并重放设备图，减少 Host 开销与设备气泡。 |
| [FlashComm](/zh/features/flashcomm/) | 在 NPU 长输入 prefill 中融合行并行通信。 |

## xLLM Service

负责引擎发现、请求调度与 KV 感知路由的集群服务层。

| 页面 | 内容 |
| --- | --- |
| [概述](/zh/xllm_service/overview/) | 组件、请求流程与调度策略。 |
| [编译与运行](/zh/xllm_service/getting_started/) | 启动 etcd、service 与引擎实例。 |
| [KV events 与 CAR](/zh/xllm_service/kv_events/) | 发布前缀元数据，用于缓存感知路由。 |
| [KV 路由验证与协议对照](/zh/xllm_service/kv_events_validation/) | 按协议验证 KV 路由行为。 |

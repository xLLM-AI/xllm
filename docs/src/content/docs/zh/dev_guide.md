---
title: "开发者指南概览"
description: "理解、扩展与验证 xLLM：请求流程、算子开发、自动调优配置、原生扩展以及测试工具。"
---

本部分面向修改 xLLM 或基于其扩展点进行开发的贡献者与集成方。建议先了解请求流程，
再阅读扩展指南，以及用于验证精度、性能和采集 Profiling 的工具。

## 架构

| 页面 | 内容 |
| --- | --- |
| [代码架构与请求流程](/zh/dev_guide/code_arch/) | 跟踪请求从 `entrypoints/xllm.cpp` 经调度器、Engine 到 Worker 的完整路径。 |
| [C++ 服务框架与 Python 模型执行](/zh/design/cpp_framework_python_model_architecture/) | xLLM 在 C++ 服务路径中执行 Python 模型的原因与分层交互方式。 |
| [DiT 架构与能力矩阵](/zh/dev_guide/dit_architecture/) | C++ 扩散模型推理路径及其能力边界。 |
| [图执行与显存复用](/zh/design/graph_mode_design/) | Graph Mode 机制、动态维度、Piecewise Graph 与可复用显存池。 |

## 扩展 xLLM

| 页面 | 内容 |
| --- | --- |
| [xLLM-Kernel 算子开发指南](/zh/dev_guide/xllm_kernel_dev/) | 为 Python 模型新增算子与实现。 |
| [昇腾 TileLang 算子开发](/zh/dev_guide/tilelang_ascend_kernel_dev/) | 新增算子或 specialization，并接入运行时 wrapper。 |
| [自动调优配置扩展](/zh/dev_guide/auto_config_dev/) | 为新的 `model_type` 增加调优后的启动配置。 |
| [原生 C++ 扩展](/zh/dev_guide/native_extensions/) | 构建并加载注册新实现的原生动态库。 |

## 验证与性能分析

| 页面 | 内容 |
| --- | --- |
| [使用 EvalScope 评测模型精度](/zh/dev_guide/accuracy_testing/) | 通过 OpenAI 兼容接口评测 LLM 与 VLM 的回答精度。 |
| [使用 EvalScope 测试推理性能](/zh/dev_guide/performance_testing/) | 以流式负载测试延迟与吞吐。 |
| [在线服务性能分析](/zh/dev_guide/online_profiling/) | 通过 `/start_profile` 与 `/stop_profile` 在运行中的服务上采集时间线。 |
| [AI 辅助开发工作流](/zh/dev_guide/ai_coding_workflow/) | 让优化与排障工作产出可复现的证据。 |

## 参考

- [服务启动参数](/zh/cli_reference/) 列出全部 gflags 及默认值。
- [实践指南](/zh/cookbook/) 提供各模型系列的部署示例。
- [支持的模型](/zh/supported_models/) 汇总已记录的硬件支持情况。

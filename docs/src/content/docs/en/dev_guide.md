---
title: "Developer Guide Overview"
description: "Understand, extend, and validate xLLM: request flow, kernels, auto config, native extensions, and test tooling."
---

This section is for contributors and integrators who change xLLM or build on
its extension points. Start with the request path, then move on to the
extension guides and the tooling used to validate accuracy, performance, and
profiles.

## Architecture

| Page | What it covers |
| --- | --- |
| [Code Architecture and Request Flow](/en/dev_guide/code_arch/) | Trace a request from `entrypoints/xllm.cpp` through the scheduler, engine, and workers. |
| [C++ Serving and Python Model Execution](/en/design/cpp_framework_python_model_architecture/) | Why xLLM runs Python models inside the C++ serving path and how the layers interact. |
| [DiT Architecture and Capability Matrix](/en/dev_guide/dit_architecture/) | The C++ diffusion inference path and its capability boundaries. |
| [Graph Execution and Memory Reuse](/en/design/graph_mode_design/) | Graph Mode, dynamic dimensions, piecewise graphs, and the reusable memory pool. |

## Extend xLLM

| Page | What it covers |
| --- | --- |
| [xLLM-Kernel Development Guide](/en/dev_guide/xllm_kernel_dev/) | Add operators and implementations for Python models. |
| [TileLang Kernel Development on Ascend NPU](/en/dev_guide/tilelang_ascend_kernel_dev/) | Add a kernel or a specialization and wire its runtime wrapper. |
| [Extending Auto Config](/en/dev_guide/auto_config_dev/) | Add a tuned launch config for a new `model_type`. |
| [Native C++ Extensions](/en/dev_guide/native_extensions/) | Build and load a native library that registers new implementations. |

## Validate and profile

| Page | What it covers |
| --- | --- |
| [Accuracy Evaluation with EvalScope](/en/dev_guide/accuracy_testing/) | Measure LLM and VLM answer accuracy through the OpenAI-compatible API. |
| [Inference Benchmarking with EvalScope](/en/dev_guide/performance_testing/) | Measure latency and throughput with streaming workloads. |
| [Profiling a Running Service](/en/dev_guide/online_profiling/) | Collect a timeline from a live server with `/start_profile` and `/stop_profile`. |
| [AI-Assisted Development Workflow](/en/dev_guide/ai_coding_workflow/) | Structure optimization and debugging work so results are reproducible. |

## Reference

- [CLI Reference](/en/cli_reference/) lists the startup parameters and their defaults.
- [CookBook](/en/cookbook/) has deployment recipes for each model family.
- [Supported Models](/en/supported_models/) compares documented hardware support.

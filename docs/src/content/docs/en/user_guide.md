---
title: "User Guide Overview"
description: "Deploy and operate xLLM: basic usage, scheduling and cache features, and the xLLM service layer."
---

This section explains how to run xLLM once a model is installed: start online
and offline services, call them through the OpenAI- and Anthropic-compatible
APIs, tune scheduling and cache features, and route requests across a cluster
with the xLLM service.

Complete [Quick Start](/en/getting_started/quick_start/) first, then pick a
page below.

## Basic usage

| Page | What it covers |
| --- | --- |
| [Multi-Machine Deployment](/en/basic_usage/multi_machine/) | Launch a distributed deployment across two machines. |
| [Online Service](/en/basic_usage/online_service/) | Start the server and call it with cURL or Python clients, including streaming. |
| [OpenAI-Compatible APIs](/en/basic_usage/openai_api/) | Use `/v1/models`, `/v1/chat/completions`, `/v1/completions`, and `/v1/embeddings` with the OpenAI client. |
| [OpenAI APIs - Vision](/en/basic_usage/openai_api_vision/) | Ask questions about images with a VLM through `image_url` content parts. |
| [OpenAI APIs - Embeddings](/en/basic_usage/openai_api_embeddings/) | Serve pooling models and request vectors from `/v1/embeddings`. |
| [Anthropic-Compatible API](/en/basic_usage/anthropic_api/) | Serve `/v1/messages` and `/v1/messages/count_tokens` to Anthropic clients. |
| [Offline Inference](/en/basic_usage/offline_service/) | Run example scripts for batch LLM, VLM, and embedding generation. |

## Advanced features

Scheduling, cache, and communication optimizations. Each page describes the
behavior, the flags that enable it, and the supported hardware.

| Feature | Summary |
| --- | --- |
| [Async schedule](/en/features/async_schedule/) | Overlap CPU scheduling of step `i+1` with device computation of step `i`. |
| [Multi-stream parallel](/en/features/multi_streams/) | Split a batch into micro-batches so communication of one overlaps computation of another. |
| [ChunkedPrefill Scheduler](/en/features/chunked_scheduler/) | Split long prompts into chunks to reduce prefill latency. |
| [Disaggregated PD](/en/features/disagg_pd/) | Run prefill and decode on separate instances to lower TTFT and TPOT. |
| [Prefix Cache Optimization](/en/features/prefix_cache/) | Reuse matching prefixes with hash-based lookup and LRU eviction. |
| [Global Multi-Level KV Cache](/en/features/global_kvcache/) | Extend the prefix cache to host memory and Mooncake Store for long contexts and cross-instance reuse. |
| [Virtual Memory for KV Cache and Model Weights](/en/features/virtual_memory/) | Enable virtual memory management for the KV cache and model weights on NPU. |
| [EP Parallelism](/en/features/moe_params/) | Serve large MoE models such as DeepSeek-R1 671B with expert parallelism. |
| [MoE Load Balancing (EPLB)](/en/features/eplb/) | Replicate hot experts and rebalance them at runtime without changing routing. |
| [MTP Speculative Inference](/en/features/mtp/) | Predict draft tokens with a multi-token-prediction head to raise generation throughput. |
| [Graph Mode](/en/features/graph_mode/) | Capture and replay device graphs to reduce host overhead and device bubbles. |
| [FlashComm](/en/features/flashcomm/) | Fuse row-parallel communication during long-input prefill on NPU. |

## xLLM service

The cluster service layer that discovers engines, schedules requests, and
routes cache-aware traffic.

| Page | What it covers |
| --- | --- |
| [Overview](/en/xllm_service/overview/) | Components, request flow, and scheduler policies. |
| [Build and run](/en/xllm_service/getting_started/) | Start etcd, the service, and engine instances. |
| [KV events and CAR](/en/xllm_service/kv_events/) | Publish prefix metadata for cache-aware routing. |
| [KV routing validation and protocol comparison](/en/xllm_service/kv_events_validation/) | Validate KV routing behavior against the protocol. |

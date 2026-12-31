---
title: "Qwen3"
description: "Deploying Qwen3 dense models and Qwen3-MoE on Ascend NPU"
sidebar:
  order: 2
---

+ Source: https://github.com/xLLM-AI/xllm

+ Mirror: https://gitcode.com/xLLM-AI/xllm

+ Weights: [modelscope-Qwen3-8B](https://www.modelscope.cn/models/Qwen/Qwen3-8B), [modelscope-Qwen3-30B-A3B](https://www.modelscope.cn/models/Qwen/Qwen3-30B-A3B)

This page covers Qwen3 dense models and Qwen3-MoE. The examples run on Ascend A2 (910B2). Both models require `--model_impl=python` on Ascend NPU. Set `--enable_graph=false` for eager execution or `--enable_graph=true` for ACL Graph.

## 1. Environment and Installation

Follow [Ascend NPU](/en/hardware/ascend_npu/) for the driver, image, container and the xLLM install. Load the toolchain inside the container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

An image that already carries the xLLM wheel provides `xllm serve`; otherwise install from source as that page describes. See [Launch xLLM](/en/getting_started/launch_xllm/) for the common flags.

## 2. Qwen3-8B on One Card

One card is one node, so at the default `--dp_size=1` the `--nnodes` value is the tensor parallel degree, and `ASCEND_RT_VISIBLE_DEVICES` picks the cards.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
MODEL_PATH=/path/to/Qwen3-8B

xllm serve "$MODEL_PATH" \
  --model_id=Qwen3-8B \
  --model_impl=python \
  --port=8010 \
  --master_node_addr=127.0.0.1:9748 \
  --nnodes=1 \
  --block_size=128 \
  --max_memory_utilization=0.9 \
  --max_tokens_per_batch=4096 \
  --max_seqs_per_batch=256 \
  --enable_chunked_prefill=true \
  --enable_schedule_overlap=true \
  --enable_prefix_cache=true \
  --enable_graph=true \
  --max_tokens_for_graph_mode=2048
```

## 3. Qwen3-30B-A3B on Two Cards (TP=2)

Expert weights are split across TP ranks, so two cards hold 30B-A3B. Each rank serves its own port; keep the `--master_node_addr` port out of that range.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
MODEL_PATH=/path/to/Qwen3-30B-A3B

xllm serve "$MODEL_PATH" \
  --model_id=Qwen3-30B-A3B \
  --model_impl=python \
  --port=8010 \
  --master_node_addr=127.0.0.1:9748 \
  --nnodes=2 \
  --block_size=128 \
  --communication_backend=hccl \
  --max_memory_utilization=0.9 \
  --max_tokens_per_batch=4096 \
  --max_seqs_per_batch=256 \
  --enable_chunked_prefill=true \
  --enable_schedule_overlap=true \
  --enable_prefix_cache=true \
  --enable_graph=true \
  --max_tokens_for_graph_mode=2048
```

## 4. Common Flags

| Flag | Default | Meaning |
|---|---|---|
| `enable_graph` | `false` | Capture and replay decode graphs; see [Graph Mode](/en/features/graph_mode/) |
| `max_tokens_for_graph_mode` | `2048` | Largest token count graph mode covers; `0` means no limit |
| `acl_graph_decode_batch_size_limit` | `16` | Decode batches above this run eager; raising it captures more graphs and uses more memory |
| `npu_kernel_backend` | `AUTO` | The Python executor uses `TORCH` on NPU |
| `enable_schedule_overlap` | `false` | Overlap scheduling with execution |
| `enable_prefix_cache` | `true` | Reuse KV of a shared prefix; turn it off when benchmarking random data |
| `communication_backend` | `hccl` | NPU communication backend; `lccl` is the alternative, `hccl` with DP |

The commands above leave `acl_graph_decode_batch_size_limit` at 16, so decode batches larger than that run eager; raise it to the batch sizes the deployment reaches. See [CLI reference](/en/cli_reference/) for the full list.

On more than one card, `XLLM_HCCL_TP_AIV=1` gives the tensor-parallel group HCCL's AIV expansion. This setting has no effect on a single card.

## 5. Checking the Service

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models

curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-8B",
    "messages": [{"role": "user", "content": "Tell me about yourself"}],
    "max_tokens": 64,
    "stream": false
  }'
```

The request `model` is the ID returned by `/v1/models`. For measurement settings see [performance testing](/en/dev_guide/performance_testing/) and [accuracy testing](/en/dev_guide/accuracy_testing/).

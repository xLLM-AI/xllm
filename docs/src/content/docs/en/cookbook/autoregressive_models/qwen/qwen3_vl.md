---
title: "Qwen3-VL"
description: "Deploying Qwen3-VL dense models on Ascend NPU"
sidebar:
  order: 3
---

+ Source: https://github.com/xLLM-AI/xllm

+ Mirror: https://gitcode.com/xLLM-AI/xllm

+ Weights: [modelscope-Qwen3-VL-8B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct)

This page covers the Qwen3-VL dense models on Ascend A2 (910B2). The commands use the Python implementation, `--backend=vlm --model_impl=python`, which the vision encoder graph of section 3 needs. For the text-only models see [Qwen3](/en/cookbook/autoregressive_models/qwen/qwen3/).

## 1. Environment and Installation

Follow [Ascend NPU](/en/hardware/ascend_npu/) for the driver, image, container and the xLLM install. Load the toolchain inside the container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

## 2. Serving on One Card

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct

xllm serve "$MODEL_PATH" \
  --model_id=Qwen3-VL-8B-Instruct \
  --backend=vlm \
  --model_impl=python \
  --python_graph_backend=aclgraph \
  --port=8010 \
  --master_node_addr=127.0.0.1:9748 \
  --nnodes=1 \
  --block_size=128 \
  --max_memory_utilization=0.9 \
  --max_tokens_per_batch=4096 \
  --max_seqs_per_batch=256 \
  --enable_chunked_prefill=true \
  --enable_schedule_overlap=true \
  --enable_graph=true \
  --max_tokens_for_graph_mode=2048 \
  --max_body_size=536870912 \
  --mm_allowed_media_origins='{"http://127.0.0.1:18003":{}}'
```

Image requests are far larger than text ones, and at higher concurrency one batch can pass the default 64 MiB brpc limit, so the command above raises `--max_body_size` to 512 MiB. A request still rejected for its size needs a larger value or less concurrency.

The server downloads images only from the origins listed in `--mm_allowed_media_origins`; the downloader connects directly and does not follow redirects. Base64 input needs no origin. See [OpenAI API: vision input](/en/basic_usage/openai_api_vision/) for the full request format.

## 3. Capturing the Vision Encoder

`--enable_graph` captures decode steps, so the vision encoder of an image request still dispatches one operator at a time from the Host. `--enable_graph_mm_encoder=true` captures it per encode shape, and `--mm_encoder_graph_capture_shapes` bounds how many shapes are kept, 8 by default. Each captured shape costs device memory in proportion to its patch count, about 30 MB to 40 MB at 256 to 784 patches on one 910B2, taken from the headroom `max_memory_utilization` leaves. Raise the count for traffic with many image sizes; shapes beyond it stay eager. [Graph Mode](/en/features/graph_mode/) and the [CLI reference](/en/cli_reference/) cover both flags, including what they do not apply to.

```bash
  --enable_graph=true \
  --enable_graph_mm_encoder=true \
  --mm_encoder_graph_capture_shapes=16
```

## 4. Checking the Service

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
```

Text-only requests look the same as for Qwen3. An image request puts the text and the `image_url` in one `content` array:

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-VL-8B-Instruct",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "http://127.0.0.1:18003/demo.jpg"}}
      ]
    }],
    "max_tokens": 64,
    "stream": false
  }'
```

Accuracy runs need a dataset with images; see [accuracy testing](/en/dev_guide/accuracy_testing/). Text-only requests never reach the vision path.

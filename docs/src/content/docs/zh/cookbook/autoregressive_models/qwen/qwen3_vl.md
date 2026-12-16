---
title: "Qwen3-VL"
description: "Qwen3-VL 稠密模型在昇腾 NPU 上的部署实践"
sidebar:
  order: 3
---

+ 源码地址：https://github.com/xLLM-AI/xllm

+ 国内可用: https://gitcode.com/xLLM-AI/xllm

+ 权重下载: [modelscope-Qwen3-VL-8B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct)

本页覆盖 Qwen3-VL 稠密模型，示例硬件为昇腾 A2（910B2）。下面的命令用 Python 实现，即
`--backend=vlm --model_impl=python`，第 3 节的视觉编码器组图只在这条实现上生效。纯文本模型的部署见
[Qwen3](/zh/cookbook/autoregressive_models/qwen/qwen3/)。

## 1.环境与安装

驱动、镜像、容器和 xLLM 安装按 [昇腾 NPU](/zh/hardware/ascend_npu/) 操作。进入容器后加载工具链：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

## 2.启动服务（单卡）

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

图文请求比纯文本请求大得多，并发高时一个批次可能超过 brpc 默认的 64 MiB 上限，上面用 `--max_body_size` 放宽到 512 MiB。
请求仍然因为体积被拒时，继续调大或降低并发。

服务只从 `--mm_allowed_media_origins` 列出的来源下载图片，下载器直连目标且不跟随重定向。Base64 输入不需要配置来源。
接口用法和完整示例见 [OpenAI 接口：视觉输入](/zh/basic_usage/openai_api_vision/)。

## 3.视觉编码器组图

`--enable_graph` 捕获的是 decode 阶段，带图请求的视觉编码器仍然逐算子由 Host 下发。开启
`--enable_graph_mm_encoder=true` 后按 encode shape 捕获编码器图，数量由 `--mm_encoder_graph_capture_shapes`
限制（默认 8）。每种 shape 的显存开销随 patch 数增长，单卡 910B2 上 256 到 784 patch 约 30 到 40 MB，占的是
`max_memory_utilization` 留下的余量。图片尺寸种类多就调大它，超出的 shape 保持 eager。两项开关的完整说明，
包括它们不生效的场景，见 [Graph Mode](/zh/features/graph_mode/) 和 [CLI 参数说明](/zh/cli_reference/)。

```bash
  --enable_graph=true \
  --enable_graph_mm_encoder=true \
  --mm_encoder_graph_capture_shapes=16
```

## 4.验证

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
```

纯文本请求和 Qwen3 一样。带图片的请求把文本和 `image_url` 放在同一个 `content` 数组里：

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-VL-8B-Instruct",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "图里有什么"},
        {"type": "image_url", "image_url": {"url": "http://127.0.0.1:18003/demo.jpg"}}
      ]
    }],
    "max_tokens": 64,
    "stream": false
  }'
```

精度评测要用带图片的数据集，口径见 [精度评测](/zh/dev_guide/accuracy_testing/)；只发纯文本请求测不到视觉部分。

---
title: "FLUX.3 Image Klein"
description: "使用 FLUX.3 Image Klein 根据文本描述生成图片"
sidebar:
  order: 4
---

## 准备权重

按照[昇腾 NPU 指南](/zh/hardware/ascend_npu/)安装 xLLM。
下载 [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)，
保留同一目录下的 `modular_model_index.json`、`text_encoder/`（含分词器）、`transformer/` 和 `vae/`。

## 用完整描述生成图片

在 `input.prompt` 中直接填写完整的场景描述。服务使用 Qwen3-VL 文本解码器，跳过独立的提示词扩写模型。
仅支持稠密 BF16 Transformer 和 FP32 VAE，以 eager 模式运行，每次请求生成一张图片。
每个 TP 进程各加载一份文本编码器。示例使用一张昇腾卡、Diffusers 0.43.0 和 Transformers 5.23.0。

示例按蒸馏模型的配置显式指定 16 步和 8192 个 token 的上限，服务默认值分别为 28 和 512。
编码器将文本补齐到 80 的倍数，长度不超过 `max_sequence_length`，该参数取值为 1 至 8192。
图像宽高须为 16 的倍数。模型忽略 `guidance_scale`，不支持参考图、布局框、负向提示词和 true CFG。

```bash
export MODEL_PATH=/path/to/flux-3-image-klein
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
xllm serve \
  --model="$MODEL_PATH" --model_id=klein --backend=dit --model_impl=python \
  --nnodes=1 --tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

```bash
curl -fsS http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "klein",
    "input": {
      "prompt": "A blue ceramic teapot on a wooden table. Soft morning light from a nearby window illuminates the glaze. Still life photography, neutral background."
    },
    "parameters": {
      "size": "512*512", "num_inference_steps": 16,
      "max_sequence_length": 8192, "seed": 42, "output_type": "base64"
    }
  }' | python3 -c 'import base64,json,sys
data = json.load(sys.stdin)["output"]["results"][0]["image"]
open("flux3.png", "wb").write(base64.b64decode(data))'
```

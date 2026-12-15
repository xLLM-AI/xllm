---
title: "Flux"
description: "FLUX.1-dev 的 Python 和 libtorch 组图"
---

本文介绍在 Ascend NPU 上用 xLLM 部署 FLUX.1-dev，并通过
`/v1/image/generation` 生成图片。当前已验证单卡 BF16 文生图，Python 组图
和 libtorch 组图都走同一个接口。

## 环境准备

按照 xLLM [Ascend NPU 环境指南](/zh/hardware/ascend_npu/) 准备开发环境，
并在仓库根目录构建和安装：

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

Python 组图另外需要 Diffusers 0.43.0 和 Transformers，NPU Docker 镜像已包含。

## 权重准备

使用 `black-forest-labs/FLUX.1-dev` 的 Diffusers 目录，`model_index.json`
以及 `transformer`、`text_encoder`、`tokenizer`、`text_encoder_2`、
`tokenizer_2`、`vae`、`scheduler` 都需要保留。

`model_index.json` 的 `_class_name` 是 `FluxPipeline`，xLLM 不按它识别模型，
而是回退到 `--model_id`，默认取 `--model` 路径的最后一段。因此权重目录要命名为
`flux`，或者显式传 `--model_id=flux`。

checkpoint 的 CLIP tokenizer 只有 `vocab.json` 和 `merges.txt`，xLLM 的 fast
tokenizer 读 `tokenizer.json`，需要先生成一份：

```bash
python tools/build_fast_tokenizer_json.py --tokenizer-dir "$MODEL_PATH/tokenizer"
```

## 启动配置

单卡 Python 组图：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MODEL_PATH=/path/to/flux

xllm serve \
  --backend=dit --model="$MODEL_PATH" --model_id=flux \
  --model_impl=python --tp_size=1 --sp_size=1 --cfg_size=1 --vae_size=1 \
  --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false \
  --dit_sparse_attention_enabled=false \
  --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

设置 `--model_impl=libtorch` 可使用 libtorch 组图，其余参数不变。

## 请求约定

`POST /v1/image/generation`：

```bash
curl http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "flux",
    "input": {"prompt": "a glass of iced coffee on a wooden table"},
    "parameters": {
      "size": "1024*1024",
      "num_inference_steps": 28,
      "guidance_scale": 3.5,
      "num_images_per_prompt": 1,
      "seed": 42
    }
  }'
```

宽高必须为正的 16 的倍数。FLUX.1-dev 推荐 `num_inference_steps=28`、
`guidance_scale=3.5`；不使用 negative prompt 和 CFG。输出沿用现有的
Base64/binary 返回协议。

## FLUX.1-Fill 和 FLUX.1-Canny

这两个模型只有 Python 组图能跑。libtorch 侧按默认的 64 通道建 `x_embedder`，
而它们的 `transformer/config.json` 写的是 384 和 128，权重加载过不了形状检查。

启动参数和上面一致，只换 `--model` 和 `--model_id`，权重目录要命名为
`fluxfill` 和 `flux_control`。

FLUX.1-Fill 要一张 `image` 和一张 `mask_image`，两个 source 的 `modality`
都必须是 `image`，掩码为白的地方被重绘：

```bash
curl http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "fluxfill",
    "input": {
      "prompt": "a red ceramic mug",
      "media_sources": [
        {"name": "image", "modality": "image", "type": "base64", "base64": "'"$IMAGE_B64"'"},
        {"name": "mask_image", "modality": "image", "type": "base64", "base64": "'"$MASK_B64"'"}
      ]
    },
    "parameters": {"size": "1024*1024", "num_inference_steps": 28, "seed": 42}
  }'
```

FLUX.1-Canny 只要一张边缘图，名字用 `image`，出的图跟着这张边缘走。两个模型的
`guidance_scale` 按各自的模型卡取，和 FLUX.1-dev 不一样。

## 当前限制

Python 组图运行在单卡上，TP、SP、CFG、DP 均为 1，要求 dense eager 执行，
transformer 权重为浮点。Cache-DiT 和 `dit_online_quantization` 这两个开关
当前只服务别的 Python 管线，对这三个模型都不生效。`strength` 字段还没有接到
请求参数上，FLUX.1-Fill 始终按完整步数重绘。

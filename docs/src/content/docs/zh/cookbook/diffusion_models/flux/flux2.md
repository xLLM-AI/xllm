---
title: "Flux2"
description: "Flux2 扩散模型推理实践指南"
sidebar:
  order: 3
---

## 准备权重

按照[昇腾 NPU 指南](/zh/hardware/ascend_npu/)安装 xLLM。

## FLUX.2 Klein

下载 [4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) 或 [9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) 蒸馏版，将 `MODEL_PATH` 指向对应目录。
服务使用权重自带的 Qwen3 编码一条 `input.prompt`。每个 TP 进程各加载一份文本编码器。
下面以单张昇腾卡为例。
`max_sequence_length` 控制截断和填充长度，取值为 1 至 512，默认为 512。

服务默认推理 28 步，请显式设置为 4 步。蒸馏版忽略 `guidance_scale`。
仅支持文生图，宽高须为 16 的倍数。不支持 Base 版、参考图、负向提示词和外部提示词嵌入。

```bash
export MODEL_PATH=/path/to/FLUX.2-klein-4B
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
    "input": {"prompt": "a blue ceramic teapot with gold trim"},
    "parameters": {
      "size": "512*512", "num_inference_steps": 4,
      "guidance_scale": 1, "seed": 42, "output_type": "base64"
    }
  }' | python3 -c 'import base64,json,sys
data = json.load(sys.stdin)["output"]["results"][0]["image"]
open("klein.png", "wb").write(base64.b64decode(data))'
```

## FLUX.2-dev

下载 [FLUX.2-dev](https://www.modelscope.cn/models/black-forest-labs/FLUX.2-dev/)，保留原始分词器模板。

DiT 服务加载 transformer、调度器和 VAE，从 `input.prompt_embed` 读取 Mistral 隐藏状态。只改请求中的文本不会重新编码。先设置 `MODEL_PATH=/path/to/FLUX.2-dev`，用一张 64 GB 昇腾卡执行下列脚本。每次更换提示词都要重新编码。复用该卡时，先退出编码进程。

```python
import os
from pathlib import Path

import torch
import torch_npu
from diffusers import Flux2Pipeline
from transformers import Mistral3ForConditionalGeneration, PixtralProcessor

root = Path(os.environ["MODEL_PATH"])
device = torch.device("npu:0")
encoder = Mistral3ForConditionalGeneration.from_pretrained(
    root / "text_encoder", dtype=torch.bfloat16, attn_implementation="sdpa"
).eval().to(device)
processor = PixtralProcessor.from_pretrained(root / "tokenizer")
pipe = Flux2Pipeline(text_encoder=encoder, tokenizer=processor, transformer=None, vae=None, scheduler=None)
with torch.inference_mode():
    prompt, _ = pipe.encode_prompt(
        prompt="a blue ceramic teapot with gold trim", device=device, max_sequence_length=128
    )
layers = prompt[0].reshape(128, 3, 5120).transpose(0, 1).cpu().contiguous()
Path("prompt.bf16").write_bytes(layers.view(torch.uint8).numpy().tobytes())
```

用两张 64 GB 昇腾 910B2 启动服务。示例使用 BF16、Diffusers 0.43.0 和 Transformers 5.23.0。

```bash
export MODEL_PATH=/path/to/FLUX.2-dev
export ASCEND_RT_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
xllm serve \
  --model="$MODEL_PATH" --model_id=flux2-test --backend=dit --model_impl=python \
  --nnodes=2 --tp_size=2 --communication_backend=hccl --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

按第 10、20、30 层的顺序传入隐藏状态。张量形状为 `[3, tokens, 5120]`，不含批次维度，支持 1 到 512 个 token。

```python
import base64
from pathlib import Path

import requests

embedding = {
    "datatype": "BF16",
    "shape": [3, 128, 5120],
    "contents": {"bytes_contents": base64.b64encode(Path("prompt.bf16").read_bytes()).decode()},
}
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "flux2-test",
        "input": {"prompt_embed": embedding},
        "parameters": {
            "size": "1024*1024",
            "num_inference_steps": 28,
            "guidance_scale": 2.5,
            "seed": 42,
            "output_type": "base64",
        },
    },
    timeout=300,
)
response.raise_for_status()
result = response.json()["output"]["results"][0]["image"]
Path("flux2.png").write_bytes(base64.b64decode(result))
```

Python 后端在 eager 模式下使用稠密注意力，每次请求生成一张图。宽高须为 16 的倍数，默认 `512*512`。去噪步数支持 1 到 1000 步，默认 28 步。引导系数默认 3.5，种子默认 42，支持显式传 0。可选的 `input.latent` 形状为 `[128, height/16, width/16]`。暂不支持参考图、负向提示词、true CFG、Cache-DiT 和量化。

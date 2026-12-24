---
title: "Flux2"
description: "CookBook recipe for Flux2 diffusion model inference"
sidebar:
  order: 3
---

## Prepare the checkpoint

Install xLLM using the [Ascend NPU guide](/en/hardware/ascend_npu/).

## FLUX.2 Klein

Use the distilled [4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) or [9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) checkpoint.
Set `MODEL_PATH` to the selected directory. The service encodes a single
`input.prompt` with the checkpoint's Qwen3 model. Each tensor-parallel rank
loads its own encoder. The example uses one Ascend NPU.
`max_sequence_length` controls truncation and padding (1 to 512, default 512).

Set `num_inference_steps` to 4 explicitly. The service defaults to 28.
Distilled Klein ignores `guidance_scale`. The backend supports text-to-image
with dimensions divisible by 16. Base checkpoints, reference images,
negative prompts and external prompt embeddings are unsupported.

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

Download [FLUX.2-dev](https://www.modelscope.cn/models/black-forest-labs/FLUX.2-dev/)
and keep the original tokenizer template.

The DiT service runs the transformer, scheduler and VAE. It reads Mistral
hidden states from `input.prompt_embed`. Changing the text alone does not
change the embedding. Run this example once per prompt with
`MODEL_PATH=/path/to/FLUX.2-dev` on a 64 GB Ascend NPU. Exit the encoder
process before reusing that device for DiT.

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

Start the service on two 64 GB Ascend 910B2 devices. The example uses
BF16, Diffusers 0.43.0 and Transformers 5.23.0.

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

Send the saved states for layers 10, 20 and 30 in that order. The tensor
shape is `[3, tokens, 5120]` with 1 to 512 tokens. There is no batch axis.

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

The Python backend generates one image per request in dense eager mode.
It accepts dimensions divisible by 16 (default `512*512`), 1 to 1000 steps
(default 28), guidance (default 3.5) and a seed (default 42, including
support for explicit zero). Optional `input.latent` has shape
`[128, height/16, width/16]`. Reference images, negative prompts, true CFG,
Cache-DiT and quantization are unsupported.

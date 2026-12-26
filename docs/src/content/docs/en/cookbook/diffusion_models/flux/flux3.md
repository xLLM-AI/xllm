---
title: "FLUX.3 Image Klein"
description: "Generate an image from a caption with FLUX.3 Image Klein"
sidebar:
  order: 4
---

## Prepare the checkpoint

Install xLLM using the [Ascend NPU guide](/en/hardware/ascend_npu/).
Download [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein).
Keep `modular_model_index.json`, `text_encoder/` (including the tokenizer),
`transformer/` and `vae/` in the same directory.

## Generate an image from a caption

Provide a complete scene description in `input.prompt`. The service uses
the Qwen3-VL text decoder directly and skips the separate prompt upsampler.
It supports one image per request in eager mode with dense BF16 transformer
weights and an FP32 VAE. Each tensor-parallel rank loads its own text encoder.
The example uses one Ascend NPU, Diffusers 0.43.0 and Transformers 5.23.0.

The example sets 16 steps and an 8192-token limit for the distilled model.
The service defaults are 28 and 512 respectively. The encoder rounds the
caption length up to a multiple of 80 tokens, capped at
`max_sequence_length` (1 to 8192). Width and height must be multiples of 16.
The model ignores `guidance_scale`. Reference images, bounding boxes,
negative prompts and true CFG are unsupported.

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

---
title: "Flux"
description: "Generate images with FLUX.1-dev on Ascend."
---

## Prepare the checkpoint

Install xLLM using the [Ascend NPU guide](/en/hardware/ascend_npu/).
Use the complete Diffusers directory for `black-forest-labs/FLUX.1-dev`.
xLLM selects `FluxPipeline` from `_class_name` in `model_index.json`.
The service ID is independent of the directory name.

If the CLIP tokenizer only has `vocab.json` and `merges.txt`, generate
`tokenizer.json` once from the repository root.

```bash
export MODEL_PATH=/path/to/FLUX.1-dev
python tools/build_fast_tokenizer_json.py --tokenizer-dir "$MODEL_PATH/tokenizer"
```

## Start the service

The example uses one 64 GB Ascend 910B2, BF16 weights, Diffusers 0.43.0
and Transformers 5.23.0. Set `--model_impl=native` to run the libtorch pipeline.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=flux-dev --backend=dit --model_impl=python \
  --nnodes=1 --tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

The Python pipeline runs one image per request in eager mode with dense
attention. It does not support negative prompts, true CFG, Cache-DiT or
online quantization.

## Generate an image

Use the service ID from `--model_id`. The Python pipeline accepts these
request parameters.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `size` | `512*512` | Width and height in pixels, each a positive multiple of 16. Use `--dit_generation_image_area_max` to cap the pixel count (default 0 for no limit). |
| `num_inference_steps` | 28 | Number of denoising steps, from 1 to 1000. |
| `guidance_scale` | 3.5 | Guidance value for FLUX.1-dev. |
| `max_sequence_length` | 512 | T5 sequence length, from 1 to 512 tokens. |
| `seed` | 42 | An explicit 0 selects seed 0. |

```bash
curl http://127.0.0.1:8000/v1/image/generation \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "flux-dev",
    "input": {"prompt": "a glass of iced coffee on a wooden table"},
    "parameters": {
      "size": "1024*1024",
      "num_inference_steps": 28,
      "guidance_scale": 3.5,
      "num_images_per_prompt": 1,
      "seed": 42,
      "output_type": "base64"
    }
  }'
```

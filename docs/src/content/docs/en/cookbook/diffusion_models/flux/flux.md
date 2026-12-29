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
and Transformers 5.23.0.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=flux-dev --model_impl=python \
  --nnodes=1 --tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

The Python pipeline runs one image per request in eager mode with dense
attention. It does not support negative prompts, true CFG or online
quantization.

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

## Generate with ComfyUI

Copy [xllm_nodes](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui/xllm_nodes)
to `ComfyUI/custom_nodes/` and restart ComfyUI. Both workflows send an
`IMAGE` to Save Image.

- **Server mode** uses the service above. Set **xLLM Server** to
  `http://127.0.0.1:8000` and model ID `flux-dev`. Connect it to
  **xLLM FLUX.1-dev Generate**. Only the server needs xLLM and weights.
- **Integrated mode** uses a local Ascend NPU. Install xLLM in ComfyUI's
  Python environment and link `$MODEL_PATH/transformer` as
  `ComfyUI/models/diffusion_models/flux1-dev`. Put CLIP-L and T5-XXL
  in `models/text_encoders` and `ae.safetensors` in `models/vae`.
  Connect **xLLM FLUX.1-dev DiT Loader** to KSampler with batch size 1,
  CFG 1 and FluxGuidance. ComfyUI handles text encoding, sampling and
  decoding. No HTTP service is needed.

Update the filenames or server address in the
[example workflows](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui/workflows).
From the repository root, submit one workflow to ComfyUI. For server mode,
replace `flux_integrated_api.json` with `flux_server_api.json`.

```bash
workflow=xllm-omni/apps/comfyui/workflows/flux_integrated_api.json
jq '{prompt: .}' "$workflow" | curl -fsS http://127.0.0.1:8188/api/prompt \
  -H 'Content-Type: application/json' --data-binary @-
```

## Inpaint with FLUX.1 Fill

Point `MODEL_PATH` at a complete `FLUX.1-Fill-dev` checkpoint with
`_class_name` set to `FluxFillPipeline`. Prepare the tokenizer and restart
the Python service as above, keeping the service ID `flux-dev`.

Use a black and white mask (`mask.png`) the same size as the source
(`image.png`). White marks the region to repaint. The pipeline uses the
full denoising schedule and decodes the entire image, so pixels outside
the mask can also change. The API ignores `strength`.

If you supply `input.masked_image_latent`, include both images as usual.
This tensor contains the encoded masked image and the mask, and takes
precedence over the uploaded mask.

```python
import base64
from pathlib import Path

import requests

files = {"image": "image.png", "mask_image": "mask.png"}
sources = [
    {
        "type": "base64",
        "modality": "image",
        "name": name,
        "base64": base64.b64encode(Path(path).read_bytes()).decode(),
    }
    for name, path in files.items()
]
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "flux-dev",
        "input": {"prompt": "a blue ceramic teapot with gold trim", "media_sources": sources},
        "parameters": {
            "size": "1024*1024",
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "seed": 42,
            "output_type": "base64",
        },
    },
    timeout=180,
)
response.raise_for_status()
result = response.json()["output"]["results"][0]["image"]
Path("filled.png").write_bytes(base64.b64decode(result))
```

## Guide generation with FLUX.1 Canny

Point `MODEL_PATH` at a complete `FLUX.1-Canny-dev` checkpoint with
`_class_name` set to `FluxControlPipeline`. Prepare the tokenizer and
restart the Python service as above. Supply a precomputed Canny edge
map (`canny.png`, white edges on black). The service expects a single image
and reads it by position.
The example names it `control_image`, but the name is optional.

```python
import base64
from pathlib import Path

import requests

files = {"control_image": "canny.png"}
sources = [
    {
        "type": "base64",
        "modality": "image",
        "name": name,
        "base64": base64.b64encode(Path(path).read_bytes()).decode(),
    }
    for name, path in files.items()
]
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "flux-dev",
        "input": {"prompt": "a blue ceramic teapot with gold trim", "media_sources": sources},
        "parameters": {
            "size": "1024*1024",
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "seed": 42,
            "output_type": "base64",
        },
    },
    timeout=180,
)
response.raise_for_status()
result = response.json()["output"]["results"][0]["image"]
Path("controlled.png").write_bytes(base64.b64decode(result))
```

## Skip denoising blocks with Cache-DiT

FLUX.1-dev, Fill and Canny can reuse residuals from earlier steps of the same
request. Reuse can change the image, even with the same seed. To compare
against dense execution, send the same request with `"enable_cache_dit": false`.

Install `cache-dit==1.5.1` in the server environment and set
`--enable_cache_dit=true` in the launch command above. Keep graph execution
and rolling load off. The service checks the dependency at startup. With
the default `false`, the server rejects requests that try to enable the cache.

To override the server settings, add these fields to the request's
`parameters` object. This example computes the first eight blocks on every
step and limits reuse to two consecutive steps.

```json
{
  "enable_cache_dit": true,
  "cache_dit_params": {
    "fn_compute_blocks": 8,
    "bn_compute_blocks": 0,
    "max_warmup_steps": 8,
    "residual_diff_threshold": 0.12,
    "max_continuous_cached_steps": 2
  }
}
```

The request inherits omitted fields from `--cache_dit_config`. Without a
configuration file, the defaults are 1 front block, 0 back blocks, 4 warmup
steps, a residual threshold of 0.24 and up to 3 consecutive cached steps.
The front count must be positive. Front and back counts together cannot
exceed the number of joint and single-stream blocks (19 + 38 for FLUX.1-dev).
An optional `static_step_mask` uses one bit per step, starting with `1`.
A `1` computes the step and a `0` reuses the cached residual.

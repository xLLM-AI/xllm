---
title: "Qwen-Image-Edit"
description: "Edit images with the Python Qwen-Image-Edit and Qwen-Image-Edit-2511 pipelines on Ascend."
---

## Choose a checkpoint

Install xLLM using the [Ascend NPU guide](/en/hardware/ascend_npu/).
Use a complete Diffusers checkpoint with its processor, tokenizer, text encoder,
transformer, VAE and scheduler. xLLM reads `_class_name` from `model_index.json`
to select the pipeline. The service ID can be any name.

| Checkpoint | Pipeline | Reference images | Example steps |
| --- | --- | --- | --- |
| Qwen-Image-Edit | `QwenImageEditPipeline` | One | 50 |
| Qwen-Image-Edit-2511 | `QwenImageEditPlusPipeline` | One or more, in order | 40 |

## Start the service

Both checkpoints require `--model_impl=python` on Ascend.
This example uses one 64 GB Ascend 910B2, BF16 weights, Diffusers 0.43.0
and Transformers 5.23.0. Set `MODEL_PATH` to the checkpoint directory.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MODEL_PATH=/path/to/Qwen-Image-Edit-2511
export OMP_NUM_THREADS=8
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=qwen-edit --model_impl=python \
  --nnodes=1 --tp_size=1 --sp_size=1 --cfg_size=1 --vae_size=1 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648
```

To distribute the transformer, set `nnodes` to `tp_size * sp_size` and expose
that many devices. The product must divide the 24 attention heads. Keep the
text encoder, VAE, CFG and data parallel sizes at 1. The Python pipelines run
one request at a time with dense attention in eager mode.

For Qwen-Image-Edit-2511 with `sp_size > 1`, the transformer overlaps image
AllToAll communication with text computation by default. Set
`--dit_sp_communication_overlap=false` to use synchronous exchanges.

## Edit an image

The Plus example combines two images. Save them as `cat.jpg` and `flower.jpg`
and run the client in another terminal. For the original Edit checkpoint, use
`references = ["cat.jpg"]`, a single-image prompt such as
`"Change the cat's fur to black."` and 50 steps.

```python
import base64
from pathlib import Path

import requests

references = ["cat.jpg", "flower.jpg"]
response = requests.post(
    "http://127.0.0.1:8000/v1/image/generation",
    json={
        "model": "qwen-edit",
        "input": {
            "images": [base64.b64encode(Path(path).read_bytes()).decode() for path in references],
            "prompt": "Place the flower from Picture 2 on the cat's head in Picture 1.",
            "negative_prompt": " ",
        },
        "parameters": {
            "size": "832*480",
            "num_inference_steps": 40,
            "true_cfg_scale": 4.0,
            "seed": 42,
        },
    },
    timeout=600,
)
response.raise_for_status()
image = response.json()["output"]["results"][0]["image"]
Path("edited.png").write_bytes(base64.b64decode(image))
```

- `size` is `width*height` in pixels. Both dimensions must be multiples of 16.
  `--dit_vae_image_size` sets the target area for each reference image
  (default 1,048,576 pixels). Enable `--dit_enable_vae_tiling=true` to reduce
  peak VAE memory.
- A nonempty negative prompt and `true_cfg_scale > 1` enable classifier-free
  guidance. The example deliberately uses a single space.
- For precomputed inputs, send `prompt_embed` and optionally `negative_prompt_embed`
  as floating-point tensors of shape `[tokens, 3584]` without a batch dimension.
  A packed initial `latent` has shape `[(height / 16) * (width / 16), 64]` and
  requires `num_images_per_prompt=1`.

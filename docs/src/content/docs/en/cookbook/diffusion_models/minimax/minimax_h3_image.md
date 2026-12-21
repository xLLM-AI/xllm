---
title: "MiniMax-H3-Image"
sidebar:
  order: 2
---

Run MiniMax-H3-Image on four Ascend 910B2 NPUs on one host for text-to-image generation and reference editing. Follow the [Ascend setup guide](/en/hardware/ascend_npu/) and install Diffusers 0.43.0 and Transformers 5.23.0.

## Download the checkpoint and start the server

Keep both index files. xLLM identifies the model through `model_index.json` and resolves the Diffusers weights through `modular_model_index.json`.

```bash
export MODEL_PATH=/path/to/MiniMax-H3-Image
hf download MiniMaxAI/MiniMax-H3-Image --local-dir "$MODEL_PATH" \
  --include model_index.json modular_model_index.json 'scheduler/*' \
  'tokenizer/*' 'processor/*' 'text_encoder/*' 'transformer_diffusers/*' 'vae_diffusers/*'

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --nnodes=4 --backend=dit --model="$MODEL_PATH" --model_id=minimax-h3-image \
  --model_impl=python --tp_size=4 --sp_size=1 --cfg_size=1 \
  --vae_size=4 --text_encoder_tp_size=4 --max_seqs_per_batch=1 \
  --enable_rolling_load=false --enable_graph=false --enable_cache_dit=false \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --dit_online_quantization=none --enable_shm=true \
  --input_shm_size=64 --output_shm_size=256 --max_body_size=2147483648 \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000
```

## Generate and edit an image

Run the following example in another terminal. The second request uses the generated image as its reference.

```python
import base64
from pathlib import Path

import requests


def generate(prompt: str, output: str, references: tuple[str, ...] = ()) -> None:
    images = [base64.b64encode(Path(path).read_bytes()).decode() for path in references]
    response = requests.post(
        "http://127.0.0.1:8000/v1/image/generation",
        json={
            "model": "minimax-h3-image",
            "input": {"prompt": prompt, "images": images},
            "parameters": {"size": "2048*2048", "seed": 42, "output_type": "base64"},
        },
        timeout=600,
    )
    response.raise_for_status()
    image = response.json()["output"]["results"][0]["image"]
    Path(output).write_bytes(base64.b64decode(image))


generate("A ceramic teapot beside an open window, morning light.", "teapot.png")
generate("Make the teapot in <Picture 1> blue. Keep the lighting.", "blue.png", ("teapot.png",))
```

- Each request produces one image. The default seed is 0. Leave the sampling parameters unset for the fixed six-step schedule with `guidance_scale` and `true_cfg_scale` both equal to 1. Supply only a positive prompt. The encoder keeps up to 4096 prompt tokens.
- `size` uses `width*height` and defaults to `2048*2048`. The internal canvas uses at least 2048 × 2048 pixels and aligns both dimensions to 32 pixels. The decoder resizes the image to the requested dimensions.
- For edits, provide up to 16 RGB images in order. Refer to them as `<Picture 1>`, `<Picture 2>` and so on. Each short edge must be at least 32 pixels and the long edge at most eight times the short edge.
- For reproducible TP4 comparisons, export `HCCL_DETERMINISTIC=true` before starting the server. Use the same parallel layout and software versions for both runs.
- With shared memory enabled, allow room for one FP32 RGB image and its header. A 4096 × 4096 image needs 192 MiB before the header, so the example sets `--output_shm_size=256`.

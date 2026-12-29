---
title: "Wan2.2 Deployment"
sidebar:
  order: 2
---

Wan2.2 I2V runs on Ascend NPUs with `--model_impl=python` and eager execution.

## Python inference on four Ascend NPUs

Use the dense `Wan-AI/Wan2.2-I2V-A14B-Diffusers` checkpoint with a UniPC
flow-matching scheduler. Install the xLLM wheel using the
[Ascend NPU guide](/en/hardware/ascend_npu/) and the same Python dependencies
as [Wan2.1 I2V](/en/cookbook/diffusion_models/wan/wan2_1/). The example below
enables Laser Attention and requires MindIE-SD. Wan2.2 conditions on the input
image through the VAE and needs no CLIP encoder or image processor.

The checkpoint root must contain `model_index.json` and the `transformer`,
`transformer_2`, `text_encoder`, `tokenizer`, `vae` and `scheduler` directories.

Both experts stay in device memory. Keep rolling load, online quantization
and sparse attention disabled. This example shards their attention and
feed-forward weights across two ranks and splits video tokens across two ranks.
Use CFG1, DP1, text encoder TP1 and one video per request.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/Wan2.2-I2V-A14B-Diffusers
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --model="$MODEL_PATH" --model_id=wan22-i2v --model_impl=python \
  --nnodes=4 --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=4 \
  --text_encoder_tp_size=1 --max_requests_per_batch=1 \
  --enable_graph=false --enable_rolling_load=false --enable_cache_dit=false \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

Save a source image as `input.jpg` and run the client in another terminal.
The Python pipeline uses the requested width and height, both multiples of 16.

```bash
python - <<'PYTHON'
import base64
from pathlib import Path

import requests

image = base64.b64encode(Path("input.jpg").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/video/generation",
    json={
        "model": "wan22-i2v",
        "input": {
            "prompt": "The camera moves slowly toward the subject.",
            "negative_prompt": "blurry, distorted, flickering",
            "media_sources": [{"type": "base64", "name": "image", "modality": "image", "base64": image}],
        },
        "parameters": {
            "size": "832*480", "num_frames": 81, "fps": 16, "num_inference_steps": 50,
            "guidance_scale": 3.5, "guidance_scale_2": 3.5, "boundary_ratio": 0.9,
            "flow_shift": 3.0, "seed": 42, "output_type": "base64",
        },
    },
    timeout=3600,
)
response.raise_for_status()
video = response.json()["output"]["results"][0]["video"]["base64"]
Path("wan22.mp4").write_bytes(base64.b64decode(video))
PYTHON
```

The high-noise expert (`transformer`) handles scheduler timesteps at or above
`boundary_ratio * num_train_timesteps`. The low-noise expert (`transformer_2`)
handles the rest. The ratio is in [0, 1] and defaults to 0.9. Set both guidance
scales explicitly. With `guidance_scale > 1`, a negative `guidance_scale_2`
reuses the first scale. The request sets `flow_shift` to the checkpoint value
of 3.0. The xLLM request default is 1.0.

Optional [Cache-DiT](/en/cookbook/diffusion_models/wan/wan2_1/#cache-dit)
keeps separate histories for each expert and guidance branch. The static
mask covers the full request. Each expert always computes its first step.

## ComfyUI Server Mode

Start the server above and [install the xLLM nodes](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui#install)
on the ComfyUI host. Connect **Load Image** and **xLLM Server** (`http://127.0.0.1:8000`,
`wan22-i2v`) to **xLLM Wan2.2 Image to Video**. Enter a prompt and connect `VIDEO`
to **Save Video**. One request carries the first frame, prompts and both guidance
scales. The server switches experts according to `boundary_ratio`.

Place the first frame at `ComfyUI/input/input.jpg` for the
[API workflow](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/apps/comfyui/workflows/wan22_i2v_api.json).
It uses the generation settings from the HTTP example above.

---
title: "MiniMax-H3"
sidebar:
  order: 1
---

This guide shows how to deploy MiniMax-H3 for text-to-video-and-audio (T2VA)
using xLLM's Python pipeline on a single host with 4 or 8 Ascend 910B2 NPUs.

## Checkpoint and dependencies

Install xLLM using the [Ascend NPU environment guide](/en/hardware/ascend_npu/).
Install PyTorch, `torch_npu`, Diffusers 0.43.0, MindIE-SD, `cache-dit==1.5.1` and FFmpeg.
Use the Diffusers checkpoint from `MiniMaxAI/MiniMax-H3` and keep the component
directories listed in `model_index.json`:

```bash
export MODEL_PATH=/path/to/MiniMax-H3

hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --local-dir "$MODEL_PATH" \
  --include model_index.json --include 'transformer/*' \
  --include 'transformer_ref/*' --include 'vae/*' --include 'audio_vae/*' \
  --include 'scheduler/*' --include 'audio_scheduler/*' --include 'processor/*' \
  --include 'text_encoder/*' --include 'tokenizer/*'
```

## Server configuration

Use this four-device TP4/SP1 configuration. For eight devices with TP8/SP1,
set `ASCEND_RT_VISIBLE_DEVICES` to `0,1,2,3,4,5,6,7` and replace the second line
with `N=8 TP=8 SP=1`.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
N=4 TP=4 SP=1
export OMP_NUM_THREADS=8 HCCL_BUFFSIZE=256
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

xllm serve \
  --nnodes="$N" --model="$MODEL_PATH" --model_id=minimax-h3 \
  --model_impl=python --dit_minimax_h3_task_type=fl2va \
  --tp_size="$TP" --sp_size="$SP" --cfg_size=1 \
  --vae_size="$N" --text_encoder_tp_size="$N" \
  --max_seqs_per_batch=1 --enable_rolling_load=false --enable_graph=false \
  --enable_shm=true --input_shm_size=16 --output_shm_size=640 \
  --dit_online_quantization=none --dit_vae_decode_dtype=fp16 \
  --dit_laser_attention_enabled=true --dit_sparse_attention_enabled=false \
  --dit_sp_communication_overlap=true --enable_cache_dit=true \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

- Without keyframes, `fl2va` runs T2VA. Allow 16 MiB of input and 640 MiB of
  output shared memory per worker.
- Keep `TP × SP = N`, CFG1 and DP1. Other layouts include TP2/SP2 on four
  devices and TP2/SP4 or TP4/SP2 on eight.
- `--vae_size` must equal `--nnodes`. Devices decode spatial video tiles in
  parallel when there are enough tiles for all ranks. Otherwise, the driver
  decodes video locally. The driver always decodes audio.
- The BF16 backbone uses MindIE-SD Laser Attention. Video VAE decoding defaults to
  `--dit_vae_decode_dtype=fp32`. The example uses `fp16` autocast on NPU, which
  requires `--dit_minimax_h3_vae_decoder_partition=false`. Audio decoding stays
  in FP32.

## ComfyUI Server Mode

Start xLLM with the [server configuration](#server-configuration) above.
ComfyUI sends text conditioning to `/v1/video/generation`. The Ascend server runs
diffusion and decodes the video and audio. You can leave `--dit_video_encoder_device`
unset and run ComfyUI without installing xLLM on the client.

### Install the nodes

Use ComfyUI with the V3 node API, native `VIDEO` support and MiniMax-H3 text
encoding. On the ComfyUI host, run these commands from the xLLM repository root
to install the
[custom nodes](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni/apps/comfyui)
and check the server connection.

```bash
export COMFYUI_DIR=/path/to/ComfyUI
cp -R xllm-omni/apps/comfyui/xllm_nodes "$COMFYUI_DIR/custom_nodes/"
curl -fsS http://127.0.0.1:8000/health
```

The server above listens on localhost. If ComfyUI runs on a different host,
forward port 8000 to that host or use an xLLM address it can reach.

### Run a workflow

Choose one of the following inputs. Restart ComfyUI after placing the file.

- For **text prompts**, save the [MiniMax-H3 video text encoder](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors)
  as `ComfyUI/models/text_encoders/minimax_h3_text_encoder.safetensors`.
  Connect **Load CLIP** (`type=minimax`) to **xLLM MiniMax-H3 Text Encode** and
  enter your prompt. The example uses CPU encoding. If you keep another filename,
  update `clip_name` in the workflow.
- For **saved conditioning**, copy a trusted [conditioning.pt](#request-format)
  to `ComfyUI/input/` and select it in **xLLM MiniMax-H3 Conditioning Loader**.
  This path skips the local text encoder.

In **xLLM Server**, set `base_url` to `http://127.0.0.1:8000` without `/v1`
and `model` to the server's `--model_id` (`minimax-h3`). Connect the server
and conditioning to **xLLM Generate MiniMax-H3**, then connect its `VIDEO`
output to **Save Video**.

To skip wiring nodes in the UI, submit an API workflow to ComfyUI with `jq`
and `curl`. For saved conditioning, set `WORKFLOW=minimax_h3_conditioning_api.json`.
If the server address or model ID differs, edit `base_url` or `model` in the JSON first.

```bash
WORKFLOW=minimax_h3_text_to_video_api.json
jq '{prompt: .}' "xllm-omni/apps/comfyui/workflows/$WORKFLOW" |
  curl -fsS http://127.0.0.1:8188/api/prompt \
    -H 'Content-Type: application/json' --data-binary @-
```

Use the returned `prompt_id` to query `GET /api/history/{prompt_id}` on ComfyUI.
The examples save a 1344×768 MP4 with 124 frames at 24 FPS and 32 kHz stereo
audio under `ComfyUI/output/video/`. Change the seed to generate another sample.
Interrupting ComfyUI stops the client from waiting. The server may still finish
the current generation.

## Raw prompt video generation

Install `pydantic>=2` and add `--dit_video_encoder_device=cpu` to the [server command](#server-configuration)
to load Qwen3-VL on the leader. A dedicated device can replace `cpu`.

```bash
curl http://127.0.0.1:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"Three cats walk along a beach"}'
```

`POST /v1/videos` creates an asynchronous job. `GET /v1/videos` lists jobs,
`GET /v1/videos/{id}` returns its lifecycle and progress, and
`GET /v1/videos/{id}/content?index=0&wait=true` waits for and downloads a result.
`DELETE /v1/videos/{id}` requests cancellation or removes a finished job.
Running jobs check cancellation at steps 0, 1 and 3, at intervals of 4 to 8
steps depending on the schedule and device count, and before decoding.
Results expire after one hour
or earlier under pressure (64 jobs, 1 GiB of MP4s). Use the matching
`--dit_minimax_h3_task_type` for each deployment. The default raw prompt limit is
1,032,192 pixels per frame (`--dit_generation_image_area_max`). For 15 seconds
at 1344x768, allow `--output_shm_size=1100` MiB per worker or disable SHM.

To receive a single MP4 directly, use `POST /v1/videos/sync`. It accepts the
same JSON or multipart input, including media and `cache_dit_params.static_step_mask`,
and supports `--dit_video_encoder_device=shared`. Omit `num_outputs_per_prompt`
or set it to `1`; multiple outputs return HTTP 400. The response is `video/mp4`
on success. No job or downloadable result is retained in the asynchronous list.

```bash
curl --fail http://127.0.0.1:8000/v1/videos/sync -H 'Content-Type: application/json' \
  -d '{"prompt":"Waves rolling onto a beach","num_outputs_per_prompt":1}' -o output.mp4
```

For either endpoint, set `task` to `fl2va` or `ref2va` and pass ordered `media_sources` with
`modality` and Base64 data. FL2VA accepts one or two images. Set
`name=last_image` for a tail-only keyframe. Ref2VA requires visual input and
accepts up to nine images, three videos, and three standalone audio clips,
with twelve references total. Set `use_audio=true` on a video reference to
reuse its soundtrack. Ref2VA also accepts multipart uploads. Send an ordered
`media_sources` JSON descriptor and one `media=@file` field per item.

The encoder reuses identical conditioning across jobs (256 MiB LRU). Check
`conditioning_cache_hit` or set `--dit_video_conditioning_cache_mib=0` to disable reuse.
This does not change Cache-DiT or denoising settings.

## Request format

`POST /v1/video/generation` does not encode `input.prompt` on its own. Run the
matching H3 text encoder first. Save the following fields from the same
encoding operation as a PyTorch dictionary in `conditioning.pt`:

- `prompt`: the original prompt string.
- `prompt_embed`: BF16 features of shape `[1, L, 5120]`. Remove the batch
  dimension and convert to FP32 for the request.
- `prompt_token_tags`: INT64 tags of shape `[L]`. T2VA uses text tags (`1`) only.

Run this example in the same directory to generate `output.mp4` with 124 frames
at 1344×768, 24 FPS and 32 kHz stereo audio:

```bash
python - <<'PY'
import base64
import json
import time
import urllib.request
from pathlib import Path

import torch

conditioning = torch.load("conditioning.pt", map_location="cpu", weights_only=True)
embedding = conditioning["prompt_embed"].squeeze(0).float().contiguous()
tags = conditioning["prompt_token_tags"].tolist()
payload = {
    "model": "minimax-h3",
    "input": {
        "prompt": conditioning["prompt"],
        "prompt_embed": {
            "name": "prompt_embed",
            "datatype": "FP32",
            "shape": list(embedding.shape),
            "contents": {"fp32_contents": embedding.flatten().tolist()},
            "parameters": {"prompt_token_tags": {"int64_tensor_param": tags}},
        },
    },
    "parameters": {
        "size": "1344*768",
        "num_inference_steps": 50,
        "seed": 1101,
        "num_frames": 124,
        "fps": 24,
        "sampling_rate": 32000,
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
        "num_videos_per_prompt": 1,
        "output_type": "base64",
        "enable_cache_dit": True,
        "cache_dit_params": {
            "Fn_compute_blocks": 1,
            "Bn_compute_blocks": 0,
            "max_warmup_steps": 4,
            "residual_diff_threshold": 0.4,
            "max_continuous_cached_steps": 4,
            "enable_taylorseer": True,
            "taylorseer_order": 2,
            "static_step_mask": "11110000100001000001000001000000100000010000010000",
        },
    },
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/video/generation",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.perf_counter()
with urllib.request.urlopen(request, timeout=3600) as response:
    body = response.read()
print(f"Backend latency: {time.perf_counter() - start:.3f} s")
result = json.loads(body)
video = result["output"]["results"][0]["video"]["base64"]
Path("output.mp4").write_bytes(base64.b64decode(video, validate=True))
PY
```

Send one prompt and request one video at a time. With `num_frames`, the aligned
duration must be 5 to 15 seconds. For an exact duration, send `seconds` instead
(4 to 15 at 24 FPS). For keyframes, send the first and optional last frame
in order in `input.media_sources`. Set both `name` and `modality` to `image`.
For a last frame alone, set `name=last_image`.
Encode the prompt with the same images in the same order.

## Cache-DiT

Keep `--enable_graph=false --enable_rolling_load=false` for Python Cache-DiT.
Use `--cache_dit_config` for server defaults and `parameters.cache_dit_params`
for per-request overrides.

In the 50-step mask above, `1` runs all blocks and `0` runs only the first block
and uses second-order TaylorSeer to forecast the middle blocks' residual.
Each rank's `Cache-DiT end` log should show 11 full steps, 39 hits and 589 block
calls. The mask overrides the dynamic threshold and consecutive hit limit.
If you change the step count, adjust the mask or remove it for dynamic caching.
Caching can affect video and audio quality. Compare the same input and seed
with `parameters.enable_cache_dit=false`.

## Ref2VA RainFusion

Keep `transformer_ref`, install TileLang and put `bisheng` on `PATH`. On 910B2,
use TP2/SP2 on four devices or any eight-device layout above. Set
`--dit_minimax_h3_task_type=ref2va` and `--dit_minimax_h3_rainfusion_enabled=true`.
Disable Laser, generic sparse attention, FP16 video VAE and VAE decoder partitioning.

Use the matching Ref2VA encoder for the prompt and references, then send the
same inputs in order in `input.media_sources`. Include visual input and at most
12 references: up to nine images, three videos and three audio clips. For example:

```json
{"type": "base64", "modality": "image", "base64": "<base64-encoded image bytes>"}
```

Use `video` or `audio` for the corresponding `modality`. Check
`MINIMAX_H3_RF_ADMISSION` in the logs to confirm whether RainFusion ran.

## Offline W8A8 weights

Use CPU PyTorch and safetensors to export the weights. The xLLM wheel
includes `xllm_omni`. To use a source checkout instead, first run
`(cd xllm-omni && python setup.py build_py --build-lib ../build/omni-python)`
at the repository root and add `$PWD/build/omni-python` to `PYTHONPATH`.

```bash
python -m xllm_omni.python.dit.quantize_minimax_h3 \
  --input-dir /path/to/MiniMax-H3 \
  --output-dir /path/to/MiniMax-H3-W8A8 \
  --component transformer
```

Use `--component transformer_ref` for Ref2VA. Point `MODEL_PATH` to the export,
keep the original checkpoint available and set `--dit_online_quantization=none`.

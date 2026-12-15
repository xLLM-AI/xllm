---
title: "MiniMax-H3 Deployment and Usage"
sidebar:
  order: 1
---

This guide serves MiniMax-H3 on Ascend NPUs with xLLM and generates video with
audio through `/v1/video/generation`. BF16 inference is validated with four
NPUs using TP2/SP2 and eight NPUs using TP2/SP4. The `fl2va` pipeline performs
text-to-video-and-audio (T2VA) when no image conditions are supplied. See
[Ref2VA RainFusion](#ref2va-rainfusion) for the Python Ref2VA path.

## Environment

Prepare the xLLM [Ascend NPU development environment](/en/hardware/ascend_npu/),
then build and install from the xLLM repository root:

```bash
git submodule update --init --recursive
python setup.py install --device npu
```

Before starting the service, load the Ascend environment and dependency library
paths. Install FFmpeg with both `ffmpeg` and `ffprobe` on `PATH`. If etcd is
enabled, also provide the Go toolchain required by
`third_party/Mooncake/mooncake-common/etcd/go.mod`.

## Checkpoint

Use the root Diffusers component layout from `MiniMaxAI/MiniMax-H3`.
The `_class_name` in `model_index.json` must be `MiniMaxH3ModularPipeline`;
keep all component directories declared in that index. With the Hugging Face
`hf` CLI available, download the components to your checkpoint directory:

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

## Text conditioning

For raw prompts, run the Python video gateway with `xllm video`. It loads the
matching Qwen3-VL encoder on CPU by default. Use `--encoder-device` to select a
separate device. Install `aiohttp` and `pydantic>=2` in the H3 environment.

```bash
xllm video --model "$MODEL_PATH" --port 8001
```

```bash
curl http://127.0.0.1:8001/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"Three cats walk along a beach"}'
```

`POST /v1/videos` creates a job. `GET /v1/videos` lists jobs,
`GET /v1/videos/{id}` returns its lifecycle and progress, and
`GET /v1/videos/{id}/content?index=0&wait=true` waits for and downloads a result.
`DELETE /v1/videos/{id}` cancels active work or removes a completed job.
Results are retained in memory for one hour, with a default capacity of 64 jobs.
Repeat `--fl2va-url` or `--ref2va-url` to configure each partition.

The gateway defaults to 1,032,192 pixels per frame (`--max-image-area`) and
1024 MiB for stored and incoming MP4s (`--result-cache-mib`). It evicts the oldest
finished jobs first and fails a generation if active jobs need more than the budget.

For step progress and cancellation, share a writable `XLLM_VIDEO_JOB_DIR` between
the driver and local gateway or control service. This adds one collective per step.
Across hosts run `xllm video-control --host 0.0.0.0 --cert-file "$CERT" --key-file "$KEY"`
on each backend and set gateway `--control-port 8002`. Both services need the same
`XLLM_VIDEO_CONTROL_TOKEN` (at least 32 characters). WSS verifies the backend hostname
and certificate chain. For a private CA set `SSL_CERT_FILE` before starting the gateway.

Use `--encoder-device npu:0` for a dedicated Ascend device. The gateway reuses up to
256 MiB of BF16 features. Set `--conditioning-cache-mib 0` to disable reuse.
Replicas generate candidates concurrently. Download by index. Set `quality` to
`full` (Cache-DiT off), `dynamic` (reduced blocks) or `balanced` (50 steps only),
or supply explicit cache settings. Omit both to inherit backend settings.

`GET /v1/videos/capabilities` returns tasks, replicas, limits and the request schema.

Set `task` to `fl2va` or `ref2va` and pass ordered `media_sources` with
`modality` and Base64 data. FL2VA accepts one or two images. Set
`name=last_image` for a tail-only keyframe. Ref2VA requires visual input and
accepts up to nine images, three videos, and three standalone audio clips,
with twelve references total. Set `use_audio=true` on a video reference to
reuse its soundtrack. Ref2VA also accepts multipart uploads. Send an ordered
`media_sources` JSON descriptor and one `media=@file` field per item.

The synchronous `/v1/video/generation` endpoint still requires precomputed features.
Obtain the features and token tags from the matching H3 encoder, then save a
PyTorch dictionary as `conditioning.pt` with the following fields. The prompt,
features, and tags must come from the same encoding operation:

| Field | Type and shape | Description |
| --- | --- | --- |
| `prompt` | String | Prompt used to produce the conditioning |
| `prompt_embed` | BF16 Tensor, `[1, L, 5120]` | H3 text features |
| `prompt_token_tags` | INT64 Tensor, `[L]` | Encoder token tags. T2VA requires text tags (`1`). Ref2VA accepts video (`0`) and text (`1`) tags. |

Send the embedding with shape `[L, 5120]` in the HTTP request; the server adds
the batch dimension. Put the token tags in the tensor's
`parameters.prompt_token_tags.int64_tensor_param`. Random tensors, embeddings
from another model, or mismatched tags are not valid substitutes.

## Start the service

Start the installed xLLM server on four available NPUs:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/path/to/MiniMax-H3
export OMP_NUM_THREADS=8
export HCCL_BUFFSIZE=256

xllm serve \
  --nnodes=4 --backend=dit --model="$MODEL_PATH" --model_id=minimax-h3 \
  --tp_size=2 --sp_size=2 --cfg_size=1 --vae_size=4 \
  --text_encoder_tp_size=1 --dit_h3_task_type=fl2va \
  --dit_laser_attention_enabled=false --dit_sparse_attention_enabled=false \
  --master_node_addr=127.0.0.1:19885 --host=127.0.0.1 --port=8000 \
  --max_body_size=2147483648 --logtostderr=true
```

For eight NPUs, set `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` and change the
following arguments:

| Layout | `--nnodes` | `--tp_size` | `--sp_size` | `--vae_size` |
| --- | --- | --- | --- | --- |
| Four NPUs | `4` | `2` | `2` | `4` |
| Eight NPUs | `8` | `2` | `4` | `8` |

`--vae_size` sets the VAE process group size independently of TP/SP and does
not contribute to the `TP * SP * CFG * DP` product. It must be positive and
divide `--nnodes`. The layouts above distribute spatial video tiles across
all NPUs for decoding, then gather and stitch the results. This setting does
not parallelize audio VAE decoding. This example uses FP32 video decoding. Each
participating NPU loads the complete video VAE weights and
holds the gathered tiles; allow device memory for these weights and decode
intermediates before enabling this configuration.

Set `--vae_size=1` for local VAE decoding without changing TP/SP. When spatial
tiling is unnecessary or there are fewer tiles than VAE ranks, each
participating rank uses local decoding, so increasing `--vae_size` does not
provide tile parallelism for those inputs.

`--max_body_size` allows for internal transfer of generated tensors; do not size
it based on the compressed MP4. The standard checkpoint has 56 attention heads,
96 video patch channels, and 32 audio channels. Parallel layouts must satisfy
`heads % (TP * SP) == 0`, `video_patch_dim % TP == 0`, and
`audio_in_channels % TP == 0`.

For Python Ref2VA on Ascend 910B2, use the four-NPU command above with
`--model_impl=python --dit_h3_task_type=ref2va` and TP2/SP2/VAE4.
Keep Laser, sparse attention and VAE decoder partitioning disabled. Leave
RainFusion off for dense attention or follow [Ref2VA RainFusion](#ref2va-rainfusion)
to enable it.

## Offline W8A8 weights

The Python MiniMax-H3 implementation on Ascend can load INT8 DiT weights with
FP32 per-output-channel scales. Export the Diffusers checkpoint from the
repository root with CPU PyTorch and safetensors:

```bash
python tools/quantize_minimax_h3.py \
  --input-dir /path/to/MiniMax-H3 \
  --output-dir /path/to/MiniMax-H3-W8A8 \
  --component transformer
```

Use `--component transformer_ref` for Ref2VA, or pass both component options
to export both transformers. The output links to the original model's
unconverted component directories. Keep the original directory available
while serving the exported checkpoint.

Use the service command above with `--model_impl=python`,
`--model=/path/to/MiniMax-H3-W8A8`, and the same task and parallel layout.
The loader selects offline W8A8 from the selected transformer's
`quant_model_description.json`. Set `--dit_online_quantization=none` when
using an offline checkpoint. Activations are quantized per token at inference
time and the W8A8 projections return BF16.

## Laser Attention

To enable Laser on Ascend NPUs, change the service argument above to
`--dit_laser_attention_enabled=true`. The default is `false`. Keep the same
checkpoint, text conditioning, request fields and parallel layout described
in this recipe; enabling Laser does not run the text encoder.

For the Python pipeline, set
`--model_impl=python --dit_laser_attention_enabled=true`.
FL2VA accepts TP/SP decompositions on four or eight NPUs with
`TP * SP = --nnodes`, CFG1, DP1, and `--vae_size=--nnodes`. Checkpoint dimensions
must satisfy the divisibility requirements above. The worker loads Laser
Attention from the matching xllm-kernel package.

| NPUs | `--tp_size` | `--sp_size` | `--vae_size` |
| --- | --- | --- | --- |
| Four | `2` | `2` | `4` |
| Four | `4` | `1` | `4` |
| Eight | `2` | `4` | `8` |
| Eight | `4` | `2` | `8` |
| Eight | `8` | `1` | `8` |

For the four-NPU Python eager layout on Ascend 910B, set
`--tp_size=4 --sp_size=1 --vae_size=4` and export `HCCL_DETERMINISTIC=true`
before starting the workers. With the standard MiniMax-H3 checkpoint and
Triton-Ascend and the TorchNPU fused collectives available, xLLM distributes
the feed-forward work by token when the padded sequence has 8,192 to 65,536
rows. xLLM handles padding internally. Video VAE decoding defaults to FP32.
To use FP16 video decoding, set `--dit_minimax_h3_video_vae_fp16=true` and
keep `--dit_minimax_h3_vae_decoder_partition=false`.

TP1 keeps the full Transformer on each NPU. Its standard BF16 weights alone
occupy about 61.7 GiB; allow additional HBM for the VAE and activations.

H3 selects Laser for self-attention with at least 2,048 live tokens and a
head dimension no greater than 128. Short sequences use the existing dense
attention operator. H3 excludes sequence-parallel padding from attention;
Laser handles its own sequence and head-dimension alignment. No additional
input padding or input-range scaling is required from the user.

This option provides dense, non-causal attention. It does not add support for
external attention masks, dropout or grouped-query attention. The model and
request limitations below still apply.

### MindIE-SD backend

Images built from this repository's A2/A3 Dockerfiles include MindIE-SD 3.3.1.
The Python pipeline uses MindIE-SD by default when Laser is enabled; no backend
environment override is needed.

The Python launcher and offline API import the SDK before NPU initialization, so
CANN can register its custom operators.
If your application initializes NPUs itself, import `mindiesd` before calling
`torch.npu.set_device` or `torch.npu.init`.

The backend protects the SDK's FP16 workspace range internally. Keep the
original model inputs and attention scale.

Keep `--model_impl=python --dit_laser_attention_enabled=true`. This selects
MindIE-SD's manual Laser implementation in BNSD layout independently of
`MINDIE_SD_FA_TYPE`; the SDK owns short-sequence and platform dispatch.
The original Ascend-C backend remains available. To select it, set
`XLLM_KERNEL_OVERRIDE_LASER_ATTENTION=ascendc` before launching xLLM or importing
its native extension. Execution errors propagate.

The MindIE-SD 3.3.1 Laser path on 910B converts V to FP16 and returns attention
in the query dtype. Its intermediate precision differs from the original
Ascend-C backend. Output-head and video VAE precision are separate settings; retain
`--dit_minimax_h3_video_vae_fp16=false` for FP32 video VAE decoding.

## Generate video and audio

Run this request from the directory containing `conditioning.pt`. The client
needs PyTorch to read the conditioning; HTTP and Base64 handling use the Python
standard library.

```bash
python - <<'PY'
import base64
import json
import urllib.request
from pathlib import Path

import torch

conditioning = torch.load("conditioning.pt", map_location="cpu", weights_only=True)
embedding = conditioning["prompt_embed"].squeeze(0).float().contiguous()
payload = {
    "model": "minimax-h3",
    "input": {
        "prompt": conditioning["prompt"],
        "prompt_embed": {
            "name": "prompt_embed",
            "datatype": "FP32",
            "shape": list(embedding.shape),
            "contents": {"fp32_contents": embedding.flatten().tolist()},
            "parameters": {"prompt_token_tags": {"int64_tensor_param": conditioning["prompt_token_tags"].tolist()}},
        },
    },
    "parameters": {
        "size": "1344*768",
        "num_inference_steps": 50,
        "seed": 42,
        "num_frames": 124,
        "fps": 24,
        "sampling_rate": 32000,
        "flow_shift": 12.0,
        "guidance_scale": 1.0,
        "num_videos_per_prompt": 1,
        "output_type": "base64",
    },
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/video/generation",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=3600) as response:
    result = json.load(response)
video = result["output"]["results"][0]["video"]["base64"]
Path("output.mp4").write_bytes(base64.b64decode(video, validate=True))
PY
```

`output.mp4` contains video and 32 kHz stereo audio. Inspect its media metadata:

```bash
ffprobe -v error -show_entries \
  stream=codec_type,width,height,nb_frames,r_frame_rate,sample_rate,channels \
  -of json output.mp4
```

For FL2VA with keyframes, add an `input.media_sources` entry for the first
frame and optionally a second entry for the last frame, in that order. Set
`name` and `modality` to `image` on each entry. For a last frame alone, use
`name=last_image`. For Base64 input, set `type` to
`base64` and put the encoded image bytes in `base64`. Generate the prompt
embedding and token tags with the same images in the same order. This request
format also works with `--model_impl=python`. The Python video encoder starts
on the host and moves to the NPU on the first keyframe request on each TP
leader. Subsequent requests reuse the resident encoder.

The current service supports batch one and `num_videos_per_prompt=1`.
For `num_frames`, H3 aligns the canvas to whole VAE clips within 5–15 seconds.
For exact duration on Python, send `seconds` alone (4–15 at 24 fps). The worker
trims video and audio to the requested length. The request above produces
1344×768 video with 124 frames at 24 FPS. Other tasks, checkpoint formats,
dtypes, and parallel layouts require separate validation.

## Ref2VA RainFusion

Run the BF16 Python Ref2VA path in the xLLM Ascend environment above. The
runtime needs `torch_npu` and TileLang for the service's Python version, and
the CANN compiler (`bisheng`) on `PATH`. Keep the `transformer_ref`
component in the model directory from [Checkpoint](#checkpoint).

Use the [service command](#start-the-service) with one of these layouts. Set
`ASCEND_RT_VISIBLE_DEVICES` to the selected devices and keep
`--cfg_size=1 --dp_size=1 --max_requests_per_batch=1`.

| Device | `--nnodes` | `--tp_size` | `--sp_size` | `--vae_size` |
| --- | ---: | ---: | ---: | ---: |
| Ascend 910B2 | 4 | 2 | 2 | 4 |
| Ascend 910B2 | 8 | 2 | 4 | 8 |
| Ascend 910B2 | 8 | 4 | 2 | 8 |
| Ascend 910B2 | 8 | 8 | 1 | 8 |
| Ascend A3 | 16 | 2 | 8 | 16 |

Set `--model_impl=python`, `--dit_h3_task_type=ref2va`, and
`--dit_minimax_h3_rainfusion_enabled=true`. Keep
`--dit_laser_attention_enabled=false` and `--dit_sparse_attention_enabled=false`.
Set `--enable_graph=false` and `--enable_rolling_load=false` for eager execution
with resident weights. Keep `--dit_minimax_h3_vae_decoder_partition=false` on
Ascend 910B2. The service prepares the TileLang kernels at startup and
rejects unsupported parallel layouts.

Follow [Text conditioning](#text-conditioning) and
[Generate video and audio](#generate-video-and-audio) to send one prompt with
its `input.prompt_embed` and `prompt_token_tags` to `/v1/video/generation`.
The request example works with text-only conditioning. When using references,
prepare conditioning with the matching H3 Ref2VA encoder for the prompt and
ordered references, then send the same media in order in `input.media_sources`.
For a reference image, add an entry of this form to the array.

```json
{"type": "base64", "modality": "image", "base64": "<base64-encoded image bytes>"}
```

Ref2VA requires visual input and accepts up to nine images, three videos and
three standalone audio clips, with at most twelve references in total.
For video and audio, use `modality: "video"` or `modality: "audio"` with the
Base64-encoded file bytes. Reference images and videos must have an aspect
ratio between 1:4 and 4:1. Reference videos must have finite, positive FPS.
Keep `sampling_rate=32000` and `num_videos_per_prompt=1`.

RainFusion uses sparse attention at zero-based steps `[8, 36)` for eligible
50-step requests. The output video grid and packed token sequence, including
reference and prompt tokens, must fit the sparse kernels' capacity. Requests
with other step counts or unsupported token geometry use dense attention.
Check `MINIMAX_H3_RF_ADMISSION` in the service logs for the selected path and
any reason for dense attention. [Cache-DiT](#python-eager-cache-dit) is optional.

## Python eager Cache-DiT

For Python TP, one exact AdaLN table per rank is retained by default for reuse
across 50-step requests. Set `--dit_minimax_h3_adaln_cache_steps=0` to disable it.

For Python TP, `--dit_minimax_h3_adaln_cache_steps=50` retains one exact AdaLN
table per rank for reuse across 50-step requests. The default is zero (off).

With TP greater than one and Cache-DiT disabled, the resident Python eager
pipeline computes each block's local AdaLN projection and gathers them together
once per denoiser call. The FP32 SiLU and BF16 modulation order are preserved.
With TP greater than one, Cache-DiT gathers the first and last groups together
and only gathers the middle blocks when they run.

With `--model_impl=python`, optional Cache-DiT 1.5.1 supports T2VA with the
Python FL2VA layouts above. Ref2VA supports the [910B2 layouts](#ref2va-rainfusion)
and TP2/SP2/VAE4, TP2/SP4/VAE8, and TP2/SP8/VAE16 on Ascend A3.
The A2/A3 Docker images install the dependency using the
`CACHE_DIT_VERSION` build argument.

Keep `--enable_graph=false --enable_rolling_load=false`.
Cache-DiT is approximate: skipped middle blocks use cached residuals or Taylor
forecasts. Video/audio output quality must be evaluated separately from latency.

Add `--enable_cache_dit=true --cache_dit_config=/path/to/cache_dit.json` to the
Python service command. The JSON file contains any of the following fields;
this example aligns with the explicit H3 comparison recipe:

```json
{
  "Fn_compute_blocks": 2,
  "Bn_compute_blocks": 1,
  "max_warmup_steps": 4,
  "residual_diff_threshold": 0.4,
  "max_continuous_cached_steps": 4,
  "enable_taylorseer": true,
  "taylorseer_order": 2
}
```

Without a file, defaults are Fn=1, Bn=0, warmup=4, threshold=0.24,
continuous limit=3, TaylorSeer=false and order=1. Each request may set
`parameters.enable_cache_dit` and partially override `parameters.cache_dit_params`
with individual fields. Explicit `false` disables caching even when the
service enables it; `0` and `-1` are preserved. In dynamic mode, a limit of `0` disables
cache hits, and `-1` removes this limit. Unknown fields are rejected. Cache-DiT 1.5.1 requires Fn >= 1 and Bn >= 0 when enabled; their sum must
not exceed the number of Transformer blocks.

Set `Fn_compute_blocks=1` and `Bn_compute_blocks=0` in the example to run only the first block on hits.
For the balanced 50-step schedule, also set `"static_step_mask": "11110000100001000001000001000000100000010000010000"`.
The mask starts with 1 and sets one bit per step (1 computes, 0 reuses), overriding the dynamic threshold
and consecutive hit limit. An empty string restores dynamic decisions (default). Both options can affect video and audio quality.

Each request starts with empty residuals, derivatives and step counters. The
actual scheduler layouts determine the cache step count, including joint
video/audio timesteps. Cache statistics in each rank's log report the effective
configuration, computed/cached steps, residual differences and actual block
calls. TP/SP decisions use the existing xLLM C++ process groups.

Server and workers must use the same build.

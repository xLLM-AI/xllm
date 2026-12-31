<!-- Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# xLLM for ComfyUI

## Server Mode

Generate video on an xLLM Ascend server and return a native ComfyUI `VIDEO`
and JSON metadata. Wan2.1 and Wan2.2 animate an input image. MiniMax-H3
generates video with audio from text conditioning. ComfyUI needs no local
xLLM installation.

## Install

Copy [`xllm_nodes`](xllm_nodes) to `ComfyUI/custom_nodes/xllm_nodes` and
restart ComfyUI. From the xLLM repository root, run

```bash
cp -R xllm-omni/apps/comfyui/xllm_nodes /path/to/ComfyUI/custom_nodes/
```

ComfyUI loads custom nodes dynamically and may not add `custom_nodes` to the
Python module search path. Use relative imports within `xllm_nodes` so the
plugin works without changing `PYTHONPATH`.

Use a ComfyUI version with the V3 API (`comfy_api.latest`) and native `VIDEO`.
ComfyUI already includes `torch` and `aiohttp`.
Set **xLLM Server** to the server's `--model_id` and base URL, for example
`http://127.0.0.1:8000` without `/v1`.

## Wan image to video

Start the Python server for the matching checkpoint. The examples use these settings.

| Model | Server ID | Width × height | Flow shift | Guidance | API workflow |
| --- | --- | --- | --- | --- | --- |
| [Wan2.1 I2V 14B](../../../docs/src/content/docs/en/cookbook/diffusion_models/wan/wan2_1.md) | `wan21-i2v` | 1280×720 | 5.0 | 5.0 | [Wan2.1](workflows/wan21_i2v_api.json) |
| [Wan2.2 I2V A14B](../../../docs/src/content/docs/en/cookbook/diffusion_models/wan/wan2_2.md) | `wan22-i2v` | 832×480 | 3.0 | 3.5 / 3.5 | [Wan2.2](workflows/wan22_i2v_api.json) |

1. Connect **Load Image** and **xLLM Server** to **xLLM Wan2.1 Image to Video**
   or **xLLM Wan2.2 Image to Video**. Enter a prompt and an optional negative prompt.
2. Choose dimensions divisible by 16. For the Wan2.1 480P checkpoint, use
   832×480 and `flow_shift=3.0`. Both nodes default to 81 frames at 16 FPS.
   The server aligns the frame count to `4 * floor(num_frames / 4) + 1`.
3. Connect `VIDEO` to **Save Video**. Wan returns a silent MP4. The `metadata`
   output contains the actual frame count, size, FPS, seed and request ID.

The node sends one RGB image as a Base64 PNG and both prompts to xLLM. The
server handles text and image encoding, denoising and VAE decoding. On Wan2.2,
`guidance_scale` controls the high-noise expert and `guidance_scale_2` controls
the low-noise expert. A negative second scale reuses the first. Set the first
scale above 1 to enable CFG for both stages. `boundary_ratio` defaults to 0.9
of the training timestep range. Both experts run in one request.

For the API examples, put `input.jpg` in `ComfyUI/input/` and submit the
workflow from the repository root. For Wan2.2, use `wan22_i2v_api.json`.

```bash
jq '{prompt: .}' xllm-omni/apps/comfyui/workflows/wan21_i2v_api.json |
  curl -sS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8188/api/prompt
```

Use the returned `prompt_id` to query `GET /api/history/{prompt_id}` on ComfyUI.
The examples save the MP4 under `ComfyUI/output/video/`.

## MiniMax-H3


Follow the [MiniMax-H3 cookbook](../../../docs/src/content/docs/en/cookbook/diffusion_models/minimax/minimax_h3.md#comfyui-server-mode)
to start `xllm serve`, prepare the text encoder and submit an example workflow.
Use `--model_impl=python` and `--dit_h3_task_type=fl2va` without keyframes.
Both workflows send precomputed conditioning, so the server can run without
a text encoder.

### Generate from text

1. Use ComfyUI's **Load CLIP** with `type=minimax` and the matching **MiniMax-H3
   video text-encoder** weights. These are the H3 Qwen3-VL-32B encoder weights
   truncated to the first 50 layers, without the final normalization or LM head.
   Select CPU if the ComfyUI host has no supported accelerator.
   Provision RAM for the encoder weights and workspace. You can also encode
   text on another machine and load the conditioning file.
2. Connect it to **xLLM MiniMax-H3 Text Encode** and enter the prompt.
3. Connect that conditioning and **xLLM Server** to **xLLM Generate MiniMax-H3**.
4. Connect `VIDEO` to **Save Video**. **Get Video Components** can extract frames,
   audio and FPS for later processing.

The text node forwards the H3 encoder's `minimax_token_tags` with the embeddings.
It accepts one unscheduled, text-only conditioning.

### Generate from existing conditioning

Put a trusted `conditioning.pt` in `ComfyUI/input/` and use **xLLM MiniMax-H3
Conditioning Loader**. Save these fields in a PyTorch dictionary.

- `prompt`: the original string used by the H3 encoder.
- `prompt_embed`: floating point `[L, 5120]` or `[1, L, 5120]`.
- `prompt_token_tags`: int64 `[L]`, all ones for the current Python T2VA path.

Loading uses `torch.load(..., weights_only=True)` on CPU. Changing file contents
invalidates the loader's cache. This route is useful for comparing a known
conditioning against a direct HTTP request.

### Parameters and results

The initial settings are 1344×768, 124 frames, 24 FPS, 50 steps and seed 42.
Each request produces one video with 32 kHz audio. xLLM aligns the dimensions and
frame count. Inspect the node's `metadata` output for the actual returned values.
Request at least 5 seconds. The server rounds the frame count up to 5 plus
a multiple of 17, and the resulting duration must be at most 15 seconds.

The nodes support text-to-video with audio. Reference media, custom samplers,
negative prompts and CFG controls are outside this workflow.

## Execution and caching

The HTTP client uses `/v1/video/generation` and base64 MP4 output. It preserves
server errors and never retries a generation automatically. Cancel stops the
client waiting. An already running server generation may continue. The node
keeps its turn on ComfyUI's execution thread while it waits, so queued workflows
can resume once the request finishes or you cancel it.

ComfyUI caches node results. Change the seed to generate a new sample. Clear the
ComfyUI execution cache after changing weights or backend implementation behind
an unchanged endpoint/model ID. Temporary MP4 files remain available to downstream
nodes and cached `VIDEO` objects. Use Save Video for durable output.

## Example API workflows

The Wan workflows above and the MiniMax-H3 [conditioning](workflows/minimax_h3_conditioning_api.json)
and [text-to-video](workflows/minimax_h3_text_to_video_api.json) examples are
ComfyUI **API prompt dictionaries**, for submission in the `prompt` field to
ComfyUI's `/api/prompt` endpoint. They are not UI-exported canvas layouts. Set the
server URL/model ID and, for MiniMax-H3 text input, replace the example `clip_name` with the
actual filename offered by Load CLIP. Build the same node chain in the UI for
interactive use.

## Test the Wan nodes

From the repository root, run the CPU request tests with PyTorch and Pillow.
Use `--noconftest` to skip native xLLM initialization in the shared test suite.

```bash
PYTHONPATH=xllm-omni/apps/comfyui python -m pytest --noconftest \
  xllm-omni/tests/python/test_comfyui_wan_i2v.py
```

To also check node registration, HTTP requests and native video output, run
both files in the ComfyUI environment with its checkout on `PYTHONPATH`.

```bash
PYTHONPATH=xllm-omni/apps/comfyui:/path/to/ComfyUI python -m pytest --noconftest \
  xllm-omni/tests/python/test_comfyui_wan_*.py
```

## Adding a video model

Keep model inputs and parameter validation together, as in
[`minimax_h3/`](xllm_nodes/minimax_h3/). Define nodes in the model's
[`nodes.py`](xllm_nodes/minimax_h3/nodes.py). Export `NODES` with model-prefixed
node IDs. [`XLLMExtension.get_node_list`](xllm_nodes/nodes.py) combines the lists.
Keep local backend imports inside loader execution so Server Mode
works without xLLM. For server nodes use the shared `SERVER`
input and pass the model's `inputs` and `parameters` to
[`execution.generate_video`](xllm_nodes/execution.py). It handles interruption
and returns a native `VIDEO` and metadata for a single Base64 MP4 response.
See [`wan/request.py`](xllm_nodes/wan/request.py) for first-frame encoding and
parameter validation. The `flux/` directory reserves the layout for future nodes.

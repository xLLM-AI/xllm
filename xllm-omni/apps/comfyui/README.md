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

Generate video with audio on an xLLM Ascend server and return a native ComfyUI
`VIDEO`. The nodes send MiniMax-H3 text conditioning to the server, which runs
the diffusion model and decoders. ComfyUI needs no local xLLM installation.

## Install

Copy [`xllm_nodes`](xllm_nodes) to `ComfyUI/custom_nodes/xllm_nodes` and
restart ComfyUI. From the xLLM repository root, run

```bash
cp -R xllm-omni/apps/comfyui/xllm_nodes /path/to/ComfyUI/custom_nodes/
```

Use a ComfyUI version with the V3 API (`comfy_api.latest`), native `VIDEO`
and MiniMax-H3 text encoding. ComfyUI already includes `torch` and `aiohttp`.

Follow the [MiniMax-H3 cookbook](../../../docs/src/content/docs/en/cookbook/diffusion_models/minimax/minimax_h3.md#comfyui-server-mode)
to start `xllm serve`, prepare the text encoder and submit an example workflow.
Use `--model_impl=python` and `--dit_h3_task_type=fl2va` without keyframes.
Both workflows send precomputed conditioning, so the server can run without
a text encoder. Set **xLLM Server** to the server's `--model_id` and base URL,
for example `http://127.0.0.1:8000` without `/v1`.

## Generate from text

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

## Generate from existing conditioning

Put a trusted `conditioning.pt` in `ComfyUI/input/` and use **xLLM MiniMax-H3
Conditioning Loader**. Save these fields in a PyTorch dictionary.

- `prompt`: the original string used by the H3 encoder.
- `prompt_embed`: floating point `[L, 5120]` or `[1, L, 5120]`.
- `prompt_token_tags`: int64 `[L]`, all ones for the current Python T2VA path.

Loading uses `torch.load(..., weights_only=True)` on CPU. Changing file contents
invalidates the loader's cache. This route is useful for comparing a known
conditioning against a direct HTTP request.

## Parameters and results

The initial settings are 1344×768, 124 frames, 24 FPS, 50 steps and seed 42.
Each request produces one video with 32 kHz audio. xLLM aligns the dimensions and
frame count. Inspect the node's `metadata` output for the actual returned values.
Request at least 5 seconds. The server rounds the frame count up to 5 plus
a multiple of 17, and the resulting duration must be at most 15 seconds.

The nodes support text-to-video with audio. Reference media, custom samplers,
negative prompts and CFG controls are outside this workflow.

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

The [conditioning](workflows/minimax_h3_conditioning_api.json) and
[text-to-video](workflows/minimax_h3_text_to_video_api.json) examples are
ComfyUI **API prompt dictionaries**, for submission in the `prompt` field to
ComfyUI's `/api/prompt` endpoint. They are not UI-exported canvas layouts. Set the
server URL/model ID and, for text input, replace the example `clip_name` with the
actual filename offered by Load CLIP. Build the same node chain in the UI for
interactive use.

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
The `wan/` and `flux/` directories reserve the model layout only. Neither
registers nodes or introduces a backend dependency.

## Integrated Mode: MiniMax-H3

Use the [joint audio/video API workflow](workflows/minimax_h3_integrated_api.json)
with a ComfyUI version that includes `EmptyMiniMaxH3LatentAV` (tested against
`cf82f2a`). Unlike Server Mode, this requires `xllm`, `xllm_omni`, Diffusers
with MiniMax-H3 support and safetensors in ComfyUI's Python environment.

For the original unquantized release, prepare the three native ComfyUI
components offline from this directory (no model download):

```bash
python tools/prepare_minimax_h3.py /models/MiniMax-H3 /private/h3-models
```

Add the output `text_encoders` and `vae` directories to ComfyUI's extra model
paths. The export includes the first 50 text layers and vision tower, video
decoder only, and audio VAE. Allow about 58 GiB of output storage and ample
host RAM. Pass `--native-dit` on the same invocation only for comparisons
against ComfyUI's `UNETLoader` (another 62 GiB under `diffusion_models`).
Use a fresh output directory. The integrated loader reads the original DiT.

1. Set `XLLMH3Loader.transformer_dir` to the local unquantized Diffusers
   `transformer/` directory containing `config.json` and either
   `diffusion_pytorch_model.safetensors` or the corresponding index and shards.
   A standalone ComfyUI checkpoint is not a Diffusers directory.
2. Replace `clip_name` and both `vae_name` values with the matching ComfyUI
   MiniMax-H3 text encoder, video VAE and audio VAE filenames. Use
   `XLLMH3VideoVAELoader` for video, including with `--cpu-vae`: it delegates
   to ComfyUI and disambiguates torch_npu's placement hook only on this VAE's
   RMSNorm instances. Audio uses the standard `VAELoader`. This does not
   patch native `UNETLoader` models: a native baseline on torch_npu needs
   a ComfyUI and backend combination without the RMSNorm hook collision.
3. Submit the graph as the `prompt` field to ComfyUI. `CLIPTextEncode` feeds
   `KSampler` with CFG 1. The `MODEL` executes local xLLM DiT forwards; ComfyUI
   owns the sampler loop and decodes both streams into a 24 fps video.

This adapter targets one sample and one device (TP1/SP1). The workflow keeps
16 of the 50 DiT blocks in CPU memory and transfers one at a time during each
forward. Set `cpu_offload_blocks` to zero for full residency only when weights
and activations fit. CPU execution is for small correctness tests.
`ModelPatcher` accounts for file bytes of the selected checkpoint shards, not
actual device residency. For the original 61.73 GiB DiT with 16 blocks offloaded,
resident weights plus one staged block are estimated at 43.69 GiB. This is not
a measured memory peak and excludes workspace, activations and runtime overhead.
For a smoke check use 64x64, five frames and two steps; these settings do not
measure production quality. For a native comparison replace only node 1 with
`UNETLoader` (`unet_name=minimax_h3.safetensors`, `weight_dtype=default`).
The standard multi-device xLLM server configuration does not apply here.
References, keyframes, masks, control patches and quantized weights are not
supported. Sampling cleanup releases the DiT before decoding. No xLLM server
or HTTP generation endpoint participates in this workflow.

### Adding an integrated loader

Return a `MODEL` instead of a generated video. In the loader's `execute` method:

```python
from ..integrated.base import bind_model
from .dit import LocalDiT, make_empty_patcher

patcher = make_empty_patcher(path, dtype)  # model-specific ComfyUI shell
return io.NodeOutput(bind_model(patcher, LocalDiT(path, dtype)))
```

Implement `LocalDiT` as an `IntegratedDiT` subclass. Call `super().__init__()`,
set `dtype` and expose any metadata or preprocessing methods the model shell
needs. Bind a fresh shell before cloning. Only the local backend loads DiT
weights; keep its modules outside ComfyUI's parameter tree. The adapter owns
model-specific validation, format conversion and device placement. For a
Diffusers transformer, construct one `Checkpoint` from `integrated.checkpoint`.
Pass its `size` to `ModelPatcher` and use `with checkpoint.open(self.check_interrupt)`
in `load()` so placement and loading use the same unique shards. Use
`single_device_parallel()` from `integrated.base` for local TP1/SP1 operations.
Clones share a backend. ComfyUI's `pre_run()` selects one active patcher at a
time; detaching an idle clone does not interrupt the active sampling run.

- `load()` opens the backend on first use. Wrap pre-sampling work that needs
  weights in `with self.execution():` as in [`minimax_h3/dit.py`](xllm_nodes/minimax_h3/dit.py).
  `unload()` must also release a partial load. `bind_model` closes the backend
  on sampling cleanup even without a detach, so external weights are released
  before VAE placement. Detach, forward failure or interruption also closes it;
  the next invocation loads it again. Explicit `close()` is idempotent.
- `forward_step(x, timestep, **conditions)` runs one local DiT evaluation.
  Handle `context`, `control`, `transformer_options` and extra conditions in
  the adapter. Return the native prediction with matching device, dtype and
  layout, whether a video tensor or separate video and audio streams.
- Reject unsupported inputs explicitly. Interrupts are checked around local
  execution; call `self.check_interrupt()` during long operations. Let errors
  propagate without retries or HTTP fallback.

### CPU regression checks

From the repository root, use a CPU environment with ComfyUI (`cf82f2a`),
its dependencies and pytest. Run the plugin independently of the native
xLLM test runtime. No model downloads or server are needed. The H3 placement
test also needs the Integrated Mode dependencies; it skips without `xllm_omni`.

```bash
PYTHONPATH="xllm-omni/apps/comfyui:$COMFYUI_DIR" python -m pytest --noconftest -q \
  xllm-omni/tests/python/test_comfyui_integrated.py
```

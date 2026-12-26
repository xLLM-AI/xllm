---
title: "DiT Architecture and Capability Matrix"
---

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

This developer guide maps the C++ diffusion runtime and its native and Python pipelines.
For deployment and request examples, use the [model recipes](/en/cookbook/diffusion_models/).
For flag definitions and defaults, use the [CLI reference](/en/cli_reference/).
The matrices below describe source integration, not a guarantee that every
checkpoint, device, batch size, or parallel configuration has been validated.

## Configuration and model initialization

| Boundary | Source and responsibility |
| --- | --- |
| Launch and configuration | [`xllm.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/entrypoints/xllm.cpp) initializes configuration, assembles runtime options, and creates the master. [`DiTConfig`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/config/dit_config.h) owns DiT flags; [`ParallelConfig`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/config/parallel_config.h) owns parallel sizes. |
| Master and engine | [`DiTMaster`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/dit_master.cpp) connects the engine, scheduler, and request handling. [`DiTEngine::init_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/dit_engine.cpp) initializes workers through the existing distributed worker manager. |
| Components and weights | [`DiTModelLoader`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model_loader/dit_model_loader.cpp) reads `model_index.json` and component configurations. Component loaders are transferred to the pipeline for weight loading. A component directory declared in the index may be required even if the pipeline does not execute that component. |
| Model construction | [`DiTWorkerImpl::init_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_worker_impl.cpp) builds `DiTModelContext`, calls [`create_dit_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/model_registry.cpp), loads weights, and creates `DiTExecutor`. The worker uses the registered DiT type from the checkpoint and falls back to the configured model ID for unknown types. |

Keep model/component arguments and parallel groups in the existing
[`DiTModelContext`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model_context/dit_model_context.h).
A configuration field being present does not establish that the selected model
consumes it. Follow its reader to the pipeline, transformer, or kernel.

## Request and execution flow

```text
HTTP service → DiTRequestParams → DiTMaster → DiTDynamicBatchScheduler
  → DiTBatch / DiTForwardInputBuilder → DiTEngine → worker RPC
  → DiTWorkerImpl → DiTExecutor → DiTModel → model pipeline
      conditioning → latents/timesteps → denoising loop
        → transformer blocks → attention / collectives / kernels
      → VAE decode → DiTForwardOutput
  → DiTBatch → DiTRequest::generate_output() → HTTP callback
```

| Step | Interface and boundary |
| --- | --- |
| Accept | Routes are registered in [`xllm_server.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/server/xllm_server.cpp). For video, [`VideoGenerationServiceImpl::process_async_impl()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/video_generation_service_impl.cpp) constructs [`DiTRequestParams`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_request_params.cpp) and binds the response callback. The request layer decodes inputs and performs request validation; model-specific checks also exist inside pipelines. |
| Enqueue and batch | `DiTMaster::handle_request()` constructs `DiTRequestState` and enqueues a request. [`DiTDynamicBatchScheduler::prepare_batch()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/scheduler/dit_scheduler.cpp) groups compatible generation parameters and media/tensor signatures. Scheduler compatibility does not override a pipeline's batch-size limits. |
| Build and dispatch | [`DiTForwardInputBuilder`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/dit_forward_input_builder.cpp) assembles `DiTModelParams`, including named tensors and their parameters. `DiTEngine::step()` sends native [`DiTForwardInput`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_forward_params.h) to workers. Input RPC conversion uses `DiTForwardInput::to_proto()` / `from_proto()` in [`dit_forward_params.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_forward_params.cpp); [`worker_model_codec_dit.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/distributed_runtime/worker_model_codec_dit.cpp) handles the worker's output conversion. |
| Execute | `DiTWorkerImpl::step()` moves inputs to the device and calls [`DiTExecutor::forward()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_executor.cpp). [`DiTModelImpl`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model/dit_model.h) runs a native pipeline. [`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/py_dit_model.cpp) runs Qwen-Image-Edit, Edit Plus, Wan I2V and MiniMax-H3 through Python. The worker synchronizes device execution and returns output only from the driver. The current result path assumes DP = 1. |
| Complete | [`DiTBatch::process_forward_output()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/batch/dit_batch.cpp) distributes results to requests. The scheduler's asynchronous response processor calls [`DiTRequest::generate_output()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_request.cpp), which encodes media, before invoking the service callback. |

For the image/video pipelines, one worker forward normally runs the entire
denoising loop and decoding. The scheduler does not select new work at each
diffusion timestep. Request cancellation checks around scheduling and response
delivery do not imply cancellation inside that loop. Do not apply the LLM
token-by-token scheduling model to this path.

## State ownership and reuse

| State | Owner and lifetime |
| --- | --- |
| Request inputs, settings, callback, output | `DiTRequest` / [`DiTRequestState`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_request_state.h) for the request lifetime. Preserve media and tensor parameters through the existing [`DiTMediaSources` / `DiTTensorSources`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/request/dit_input_sources.h) representations. |
| Batch and forward input | The scheduler selects requests into `DiTBatch`; the builder creates one execution's `DiTForwardInput`. The pipeline owns its local latents, timesteps, and intermediate tensors during forward. |
| Model, executor, weights | `DiTWorkerImpl` owns the model and executor; the executor references the model. Registered pipeline modules own loaded components across requests. |
| Parallel groups | Existing parallel-state initialization supplies process groups through `ParallelArgs` in `DiTModelContext`. Models retain group pointers rather than creating another rank mapping. |
| Python Cache-DiT | [`CacheDiTRuntime`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/cache_dit/runtime.py) tracks cache history per request in Wan I2V and MiniMax-H3. Qwen-Image-Edit and Edit Plus execute every transformer block. |
| SP padding for Qwen-Image-Edit and Edit Plus | The [Python transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/qwen_image.py) pads image and text sequences independently. It uses the original lengths for the current request to remove padding before joint attention. |

Reuse the input builder/RPC codecs for new request data, the model registry and
component loader for new pipelines, and existing parallel linear layers and
collectives for tensor distribution.

## Model capability matrix

“Connected” means an execution path exists in the linked implementation.
“Not connected” means that implementation does not wire the capability; a
global flag or a related model's support does not enable it automatically.
The parallel column concerns the diffusion transformer, not its text encoder.

| Pipeline family / source | Conditioning | Transformer TP / SP | Laser / sparse attention | VAE path |
| --- | --- | --- | --- | --- |
| [FLUX.1-dev, Fill and Control](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/flux.py) | CLIP and T5 or supplied embeddings | Single rank | Dense attention only | Image VAE |
| [FLUX.2 Klein 4B / 9B](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/flux2.py) | Qwen3 in the DiT worker | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/flux2.py) supports TP only | Dense attention only | Image VAE |
| [FLUX.2-dev](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/flux2.py) | Supplied Mistral hidden states | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/flux2.py) supports TP only | Dense attention only | Image VAE |
| [Qwen-Image-Edit and Edit Plus](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/qwen_image_edit.py) | Qwen2.5-VL or supplied embeddings | TP and SP in the Python [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/qwen_image.py) | Dense attention only | Image VAE with optional tiling, `vae_size=1` |
| [Wan I2V](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/wan_i2v.py) | UMT5 or supplied embeddings, plus CLIP image features for Wan2.1 | TP and SP in the Python [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/wan_i2v.py) | Optional Laser for both versions and RainFusion for Wan2.1 | Height-parallel video VAE |
| [MiniMax-H3](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/minimax_h3.py) | Supplied H3 embeddings and token tags; no raw-text encoder execution | TP and SP connected in [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/minimax_h3.py) | Dense by default, optional Laser for FL2VA or RainFusion for supported Ref2VA layouts | Spatially tiled video VAE and driver-side audio decoding |

### Configuration scope and constraints

| Configuration | Actual scope and constraints |
| --- | --- |
| `tp_size`, `sp_size`, `cfg_size` | [`DiTMapping`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/parallel_state/dit_mapping.cpp) checks `TP × SP × CFG × DP = world_size`; CFG is 1 or 2. Current DiT result collection assumes DP = 1. The model must actually use the groups. Wan I2V, Qwen-Image-Edit and Edit Plus require `cfg_size=1` and `text_encoder_tp_size=1`. |
| `vae_size`, `text_encoder_tp_size` | Overlay subgroups on the same world, not extra ranks multiplied into the world size. Group sizes must divide the world size. The selected VAE/encoder must use the group. H3 does not execute a text encoder. |
| `dit_sp_communication_overlap` | With `--model_impl=python` and `sp_size > 1`, H3 and Wan I2V overlap SP communication with computation by default. For Wan, this applies only to video self-attention. Set `--dit_sp_communication_overlap=false` at startup to use synchronous SP exchanges. |
| `dit_laser_attention_enabled` | Wan video self-attention and H3 FL2VA can use [Laser](https://github.com/xLLM-AI/xllm/blob/main/xllm-kernel/python/xllm_kernel/ops/attention/laser/__init__.py) with at least 2,048 live tokens after removing SP padding. H3 limits the head dimension to 128. Wan2.1 uses RainFusion first on eligible steps. |
| `dit_sparse_attention_*` | Controls [Wan2.1 I2V](/en/cookbook/diffusion_models/wan/wan2_1/) RainFusion. [Wan2.2 I2V](/en/cookbook/diffusion_models/wan/wan2_2/) requires dense attention. |
| `dit_enable_vae_tiling`, `dit_vae_image_size` | For Qwen-Image-Edit and Edit Plus, the first flag enables VAE tiling and the second sets the target pixel area for each reference image. |

### MiniMax-H3 boundaries

MiniMax-H3 runs with `--model_impl=python` on Ascend. The
[backend registration](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/npu_model_metadata.h)
preserves the checkpoint type even with a custom `--model_id`.
[`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/py_dit_model.cpp)
provides process group operations to the Python pipeline. The
[media stage](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/stages/minimax_h3_media.py)
prepares keyframes and calls the video and audio VAEs to encode reference
images, video and audio.

For `/v1/videos` and `/v1/videos/sync`, the API service's
[`VideoRequestAdapter`](https://github.com/xLLM-AI/xllm/blob/main/xllm/api_service/video_request_adapter.cpp)
passes JSON or multipart inputs to the Python
[`VideoRequestProcessor`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/video_request.py).
The adapter applies the model policy before admission. After admission,
`DiTRequestParams` decodes media and the adapter attaches prompt embeddings
or the inputs for the shared encoder on the workers.

Each video uses H3 prompt embeddings and token tags.
`prepare_conditioning()` refines these features before denoising. The
[H3 recipe](/en/cookbook/diffusion_models/minimax/minimax_h3/) covers input
format, parallel layouts and optional Cache-DiT with resident weights.

The [video VAE](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/vaes/minimax_h3_vae.py)
uses all ranks (`vae_size = world_size`). When there are at least as many
spatial tiles as ranks, the group distributes and gathers the tiles and the
driver blends their overlaps. With fewer tiles, the default decoder runs
locally on the driver.

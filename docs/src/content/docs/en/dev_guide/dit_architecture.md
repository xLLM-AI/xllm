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

The Ascend diffusion service lives in [`xllm-omni`](https://github.com/xLLM-AI/xllm/tree/main/xllm-omni). Its C++ server,
scheduler and workers drive the Python pipelines. See the [model recipes](/en/cookbook/diffusion_models/)
for requests and the [CLI reference](/en/cli_reference/) for flags. The matrix
summarizes the paths implemented for each model family.

## Build and startup

The NPU wheel builds `xllm-kernel`, then `xllm`, then `xllm-omni`.
[`setup.py`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/setup.py) installs
`xllm_omni` alongside `xllm` and `xllm_kernel` in the same wheel. The
`xllm_omni` package contains the launcher, `python/dit`, `libxllm_omni.so`
and `include/xllm-omni/proto/`. Import pipelines from `xllm_omni.python.dit`.
The server, Python bindings, spawned workers and Omni link the same
`xllm/libxllm_core.so`. The runtime owns the registries,
flags and common worker protocol. Omni compiles all diffusion schemas into
`libxllm_omni.so`, including the image and video APIs, execution messages
and Cache-DiT parameters.

The top-level CMake project expects the `xllm-omni` directory on every platform.
Omni registers its native targets and tests only for NPU builds.
Building the `xllm` target alone skips the Omni library and its protobuf generation.

`xllm serve` detects diffusion pipelines automatically. Pass `--model_impl=python`
to use the Python implementation. Use `xllm serve <model-path> --help`
to see the options for that checkpoint.

Before starting any ranks, the [public launcher](https://github.com/xLLM-AI/xllm/blob/main/launch_server.py)
asks the [Omni launcher](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/entrypoints/launch_server.py)
to check `model_index.json`, or `modular_model_index.json` if the first
file is absent. It looks up `_class_name` in the pipeline registry. A known
class works even if the index omits `_diffusers_version`. Only diffusion
ranks load `libxllm_omni.so` through its Python binding to run the C++
server. Language and vision-language models use the native `xllm` executable.

`XllmOmniServer` registers [`xllm.proto.XllmOmniAPIService`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/proto/xllm_omni_service.proto)
on the host port. Native brpc clients must regenerate their stubs and call
`ImageGeneration` and `VideoGeneration` on this service. HTTP clients keep
`/v1/image/generation`, `/v1/video/generation`, `/v1/videos` and the video job
paths. The host still serves `/v1/models` and management endpoints.
`xllm-service` builds against `XllmAPIService` using only the host schemas.

The internal [DiT services](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/proto/dit.proto)
reuse the existing worker and master ports. `DiTWorker.ExecuteDITModel`
shares a connection with worker health checks and model initialization.
`DiTCollective.Checkpoint` handles progress and cancellation alongside
`Collective.Sync`. Upgrade the master and workers together.

| Boundary | Responsibility |
| --- | --- |
| Server | [`xllm_omni.cpp`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/entrypoints/xllm_omni.cpp) initializes diffusion settings and `DiTMaster`. On rank zero, [`XllmOmniServer`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/server/xllm_omni_server.cpp) registers image, video and shared control endpoints. |
| Configuration | [`DiTConfig`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/config/dit_config.h) owns diffusion options. [`DiTMaster`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/distributed_runtime/dit_master.cpp) combines them with shared runtime options, validates the model policy and starts the scheduler and engine. |
| Workers | [`DiTEngine`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/distributed_runtime/dit_engine.cpp) supplies the distributed worker manager with a DiT worker service and a collective service for progress and cancellation. |
| Weights | [`DiTModelLoader`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model_loader/dit_model_loader.cpp) reads `model_index.json` or, if absent, `modular_model_index.json` before loading component configurations. Components declared in the index may need a directory even when a particular pipeline skips their weights. |
| Pipeline | [`DiTWorker::init_model()`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/runtime/dit_worker.cpp) builds a temporary [`DiTModelContext`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model_context/dit_model_context.h). [`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/runtime/py_dit_model.cpp) resolves the Python pipeline and loads the components it requests. |

## Request and execution flow

```text
DiTAPIService → DiTRequestParams → DiTMaster → DiTScheduler
  → DiTBatch → DiTForwardInputBuilder → DiTEngine → DiTWorkerTransport
  → DiTWorkerService → DiTWorker → PyDiTModel → Python pipeline
      conditioning → denoising → VAE decoding → DiTForwardOutput
  → DiTBatch → DiTRequest::generate_output() → HTTP callback
```

1. [`DiTAPIService`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/api_service/dit_api_service.cpp) adds the image and video routes. The request layer decodes sources and applies the [model policy](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model/dit_model_policy.cpp).
2. [`DiTScheduler`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/scheduler/dit_scheduler.cpp) groups compatible generation parameters and media/tensor signatures. The [input builder](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/batch/dit_forward_input_builder.cpp) retains named tensors and their metadata.
3. [`DiTWorkerTransport`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/transport/dit_worker_transport.cpp) sends generation input through shared memory when enabled and the payload fits. Otherwise it uses RPC. Encoder and release commands use RPC to address only the ranks that own the conditioning.
4. [`DiTWorkerService`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/distributed_runtime/dit_worker_service.cpp) runs the model on its device thread. A generation forward includes the denoising loop. Pipelines that support progress checkpoints can stop a cancelled job inside that loop.
5. [`DiTBatch`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/batch/dit_batch.cpp) distributes the output to requests. [`DiTRequest`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/request/dit_request.cpp) prepares media for the response callback.

## State ownership and reuse

| State | Owner and lifetime |
| --- | --- |
| Inputs and results | [`DiTRequestState`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/request/dit_request_state.h) belongs to a request. Shapes, values and parameters travel with [named media and tensor sources](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/request/dit_input_sources.h). |
| Batch | The scheduler owns the current batch. Its pipeline keeps intermediate tensors, latents and timesteps local to the forward. |
| Model | Each worker owns its model and [process groups](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/parallel_state/dit_parallel_args.cpp). The Python pipeline reuses loaded components across requests. |
| Python Cache-DiT | [`CacheDiTRuntime`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/cache_dit/runtime.py) tracks per-request history for Wan I2V and MiniMax-H3. Qwen-Image-Edit and Edit Plus execute every transformer block. |
| SP padding | The [Qwen image transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/qwen_image.py) pads image and text sequences independently and removes padding before joint attention. |

## Model capability matrix

“Connected” means an execution path exists in the linked implementation.
“Not connected” means that implementation does not wire the capability; a
global flag or a related model's support does not enable it automatically.
The parallel column concerns the diffusion transformer, not its text encoder.

| Pipeline family / source | Conditioning | Transformer TP / SP | Laser / sparse attention | VAE path |
| --- | --- | --- | --- | --- |
| [FLUX.1-dev, Fill and Control](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux.py) | CLIP and T5 or supplied embeddings | Single rank | Dense attention only | Image VAE |
| [FLUX.3 Image Klein](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux3.py) | Qwen3-VL text decoder | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/flux3.py) supports TP only | Dense attention only | Image VAE |
| [FLUX.2-dev](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux2.py) | Supplied Mistral hidden states | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/flux2.py) supports TP only | Dense attention only | Image VAE |
| [FLUX.2 Klein 4B / 9B](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/flux2.py) | Qwen3 in the DiT worker | [Transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/flux2.py) supports TP only | Dense attention only | Image VAE |
| [Qwen-Image-Edit and Edit Plus](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/qwen_image_edit.py) | Qwen2.5-VL or supplied embeddings | TP and SP in the Python [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/qwen_image.py) | Dense attention only | Image VAE with optional tiling, `vae_size=1` |
| [Wan I2V](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/wan_i2v.py) | UMT5 or supplied embeddings, plus CLIP image features for Wan2.1 | TP and SP in the Python [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/wan_i2v.py) | Optional Laser for both versions and RainFusion for Wan2.1 | Height-parallel video VAE |
| [MiniMax-H3](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/pipelines/minimax_h3.py) | Supplied H3 embeddings and token tags; no raw-text encoder execution | TP and SP connected in [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/transformers/minimax_h3.py) | Dense by default, optional Laser for FL2VA or RainFusion for supported Ref2VA layouts | Spatially tiled video VAE and driver-side audio decoding |

### Configuration scope and constraints

| Configuration | Actual scope and constraints |
| --- | --- |
| `tp_size`, `sp_size`, `cfg_size` | [`DiTParallelArgs`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/parallel_state/dit_parallel_args.cpp) checks `TP × SP × CFG × DP = world_size`; CFG is 1 or 2. Current DiT result collection assumes DP = 1. The model must actually use the groups. Wan I2V, Qwen-Image-Edit and Edit Plus require `cfg_size=1` and `text_encoder_tp_size=1`. |
| `vae_size`, `text_encoder_tp_size` | Overlay subgroups on the same world, not extra ranks multiplied into the world size. Group sizes must divide the world size. The selected VAE/encoder must use the group. H3 does not execute a text encoder. |
| `dit_sp_communication_overlap` | With `--model_impl=python` and `sp_size > 1`, H3 and Wan I2V overlap SP communication with computation by default. For Wan, this applies only to video self-attention. Set `--dit_sp_communication_overlap=false` at startup to use synchronous SP exchanges. |
| `dit_laser_attention_enabled` | Wan video self-attention and H3 FL2VA can use [Laser](https://github.com/xLLM-AI/xllm/blob/main/xllm-kernel/python/xllm_kernel/ops/attention/laser/__init__.py) with at least 2,048 live tokens after removing SP padding. H3 limits the head dimension to 128. Wan2.1 uses RainFusion first on eligible steps. |
| `dit_sparse_attention_*` | Controls [Wan2.1 I2V](/en/cookbook/diffusion_models/wan/wan2_1/) RainFusion. [Wan2.2 I2V](/en/cookbook/diffusion_models/wan/wan2_2/) requires dense attention. |
| `dit_enable_vae_tiling`, `dit_vae_image_size` | For Qwen-Image-Edit and Edit Plus, the first flag enables VAE tiling and the second sets the target pixel area for each reference image. |

### MiniMax-H3 boundaries

MiniMax-H3 runs with `--model_impl=python` on Ascend. The
[model policy](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/framework/model/dit_model_policy.cpp)
preserves the checkpoint type even with a custom `--model_id`.
[`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/core/runtime/py_dit_model.cpp)
provides process group operations to the Python pipeline. The
[media stage](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/stages/minimax_h3_media.py)
prepares keyframes and calls the video and audio VAEs to encode reference
images, video and audio.

For `/v1/videos` and `/v1/videos/sync`, the API service's
[`VideoRequestAdapter`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/api_service/video_request_adapter.cpp)
passes JSON or multipart inputs to the Python
[`VideoRequestProcessor`](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/video_request.py).
The adapter applies the model policy before admission. After admission,
`DiTRequestParams` decodes media and the adapter attaches prompt embeddings
or the inputs for the shared encoder on the workers.

Each video uses H3 prompt embeddings and token tags.
`prepare_conditioning()` refines these features before denoising. The
[H3 recipe](/en/cookbook/diffusion_models/minimax/minimax_h3/) covers input
format, parallel layouts and optional Cache-DiT with resident weights.

The [video VAE](https://github.com/xLLM-AI/xllm/blob/main/xllm-omni/python/dit/models/vaes/minimax_h3_vae.py)
uses all ranks (`vae_size = world_size`). When there are at least as many
spatial tiles as ranks, the group distributes and gathers the tiles and the
driver blends their overlaps. With fewer tiles, the default decoder runs
locally on the driver.

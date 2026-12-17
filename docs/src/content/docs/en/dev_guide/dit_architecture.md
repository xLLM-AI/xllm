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

This developer guide maps the current C++ diffusion inference path and capability boundaries.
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
| Execute | `DiTWorkerImpl::step()` moves inputs to the device and calls [`DiTExecutor::forward()`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/runtime/dit_executor.cpp). [`DiTModelImpl`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/model/dit_model.h) delegates to the registered pipeline. The worker synchronizes device execution and returns output only from the driver. The current result path assumes DP = 1. |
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
| Python Cache-DiT | [`CacheDiTRuntime`](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/cache_dit/runtime.py) belongs to each Python pipeline. Each request starts and ends its own cache history. C++ pipelines execute every transformer block. |
| SP padding metadata | [`SequenceParallelMixin`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/utils/dit_parallel_mixin.h) records padding in an inline static map, cleared at `sequence_parallel_forward()` entry. Qwen-Image uses a separate process-wide singleton, [`SequenceParallelPadManager`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/utils/sequence_parallel_pad_manager.h). Neither representation provides request ownership of padding state. |

Reuse the input builder/RPC codecs for new request data, the model registry and
component loader for new pipelines, and existing parallel linear layers and
collectives for tensor distribution. Before reusing a mixin, check its tensor
layout and state contract at the intended call site.

## Model capability matrix

“Connected” means an execution path exists in the linked implementation.
“Not connected” means that implementation does not wire the capability; a
global flag or a related model's support does not enable it automatically.
The parallel column concerns the diffusion transformer, not its text encoder.

| Pipeline family / source | Conditioning | Transformer TP / SP | Laser / sparse attention | VAE path |
| --- | --- | --- | --- | --- |
| [Flux](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_flux.h), [Fill](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_flux_fill.h), [Control](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_flux_control.h) | Pipeline text encoders | No explicit DiT TP/SP wiring in [Flux transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/transformers/transformer_flux.h) | Not connected | Pipeline-local image VAE |
| [Flux2](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_flux2.h) | Pipeline text encoder | TP connected; SP not connected in [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/transformers/transformer_flux2.h) | Not connected | Pipeline-local image VAE |
| [Qwen-Image Edit Plus](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_qwenimage_edit_plus.h) | Pipeline Qwen2.5-VL / supplied embeddings | SP connected in [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/transformers/transformer_qwen_image.h); no explicit DiT TP wiring | Not connected | Width-parallel VAE; pipeline reads `dit_enable_vae_tiling` |
| [Wan I2V](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_wan_i2v.h) | Pipeline UMT5 / supplied embeddings | TP and SP connected in [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/transformers/transformer_wan.h) | NPU Laser for equal-length Q/K; sparse path selected before dense/Laser | Width-parallel video VAE |
| [MiniMax-H3](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/pipelines/minimax_h3.py) | Supplied H3 embeddings and token tags; no raw-text encoder execution | TP and SP connected in [transformer](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/transformers/minimax_h3.py) | Dense by default, optional Laser for FL2VA or RainFusion for supported Ref2VA layouts | Spatially tiled video VAE and driver-side audio decoding |

Other registered paths include [LongCat-Image](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_longcat_image.h),
[LongCat-Image Edit](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_longcat_image_edit.h),
and [LongCat AudioDiT](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/pipelines/pipeline_longcat_audiodit.h).
Their transformers do not wire the generic DiT Cache mixin or the Laser flag.
Registration alone does not imply the image/video capabilities in the table.

### Configuration scope and constraints

| Configuration | Actual scope and constraints |
| --- | --- |
| `tp_size`, `sp_size`, `cfg_size` | [`DiTMapping`](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/framework/parallel_state/dit_mapping.cpp) checks `TP × SP × CFG × DP = world_size`; CFG is 1 or 2. Current DiT result collection assumes DP = 1. The model must actually use the groups. Wan uses `CFGParallelMixin`; Qwen-Image has its own CFG branch. |
| `vae_size`, `text_encoder_tp_size` | Overlay subgroups on the same world, not extra ranks multiplied into the world size. Group sizes must divide the world size. The selected VAE/encoder must use the group. H3 does not execute a text encoder. |
| `dit_sp_communication_overlap` | With `--model_impl=python` and `sp_size > 1`, H3 and [Wan2.1 I2V](/en/cookbook/diffusion_models/wan/wan2_1/) overlap SP communication with computation by default. For Wan, this applies only to video self-attention. Set `--dit_sp_communication_overlap=false` at startup to use synchronous SP exchanges. |
| `dit_laser_attention_enabled` | Read by Wan and H3 NPU attention. Wan selects Laser for equal-length Q/K after the sparse branch. H3 FL2VA selects Laser for at least 2,048 live tokens and head dimensions up to 128, excluding SP padding first. The [Laser wrapper](https://github.com/xLLM-AI/xllm/blob/main/xllm/core/kernels/npu/xllm_ops/laser_attention.cpp) accepts BNSD tensors, preserves BF16/FP16 input dtype, and pads sequence/head dimensions. |
| `dit_sparse_attention_*` | Wired through Wan's sparse attention path. Not a generic switch for H3 or the other transformers in the table. |
| `dit_enable_vae_tiling` | Read by the Qwen-Image Edit Plus pipeline. It does not control H3's model-specific tiling and is separate from `vae_size`. |

### MiniMax-H3 boundaries

MiniMax-H3 runs with `--model_impl=python` on Ascend. The
[backend registration](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/npu_model_metadata.h)
preserves the checkpoint type even with a custom `--model_id`.
[`PyDiTModel`](https://github.com/xLLM-AI/xllm/blob/main/xllm/models/dit/py_dit_model.cpp)
provides media preprocessing and process group operations to the Python pipeline.

Each request supplies H3 prompt embeddings and token tags for one video.
`prepare_conditioning()` refines these features before denoising. The
[H3 recipe](/en/cookbook/diffusion_models/minimax/minimax_h3/) covers input
format, parallel layouts and optional Cache-DiT with resident weights.

The [video VAE](https://github.com/xLLM-AI/xllm/blob/main/xllm/python/dit/models/vaes/minimax_h3_vae.py)
uses all ranks (`vae_size = world_size`). When there are at least as many
spatial tiles as ranks, the group distributes and gathers the tiles and the
driver blends their overlaps. With fewer tiles, the default decoder runs
locally on the driver.

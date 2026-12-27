# Release xllm 0.13.0

## **Major Features and Improvements**

### Highlights

- Serve DeepSeek-V4.1 Flash with multimodal inputs and DSML tool calls, and run MiniMax-M3.1-Flash with W8A8 weights and DSpark on Ascend A3.
- Generate and edit images and videos through Python diffusion pipelines for MiniMax-H3, Wan, FLUX and Qwen Image Edit. MiniMax-H3 supports both synchronous MP4 responses and asynchronous video jobs.
- Reuse KV cache across requests and workers with virtual prefix caching, shared hybrid cache storage and an LMCache backend for Global KV Store.
- Deploy the xLLM Service gateway from this repository or its standalone Linux wheel. The gateway supports image-text chat with disaggregated prefill and decode.

### Model Support

- Add DeepSeek-V4.1 Flash inference on Ascend, including W4A8 and W8A8 ACL graphs, data-parallel decode and incremental parsing of tool arguments. Reduce DSpark decode overhead by copying only live sliding-window page entries into the draft graph.
- Add GLM-5.x inference on Ascend A5 and a deployment guide for GLM-5.4. Extend GLM-5.3 with sequence parallelism and native chat rendering for both GLM-5.3 and GLM-5.3-Flash.
- Support W8A8 MiniMax-M3 and MiniMax-M3.1-Flash on Ascend A3. Add DeepSeek-OCR on NPU and GLM5-Next multi-token prediction (MTP) on MLU.
- Add Python Qwen3-MoE execution with expert parallelism. Extend Qwen3.5 with DSpark on NPU and support graph capture for the Qwen3-VL vision encoder.
- Support resident FP8 E4M3 KV pages in the CUDA Python executor on SM90 GPUs with virtual memory disabled.

### Image and Video Generation

- Run MiniMax-H3 in Python for text, keyframe and reference inputs. Distribute prompt encoding across workers, overlap video and audio decoding, and support online and offline W8A8 quantization.
- Add Wan2.1 and Wan2.2 image-to-video pipelines on Ascend. Wan2.1 supports W8A8, parallel VAE processing and reuse of static cross-attention keys and values across denoising steps.
- Add FLUX.1-dev, Fill and Control, tensor-parallel FLUX.2-dev, and Qwen Image Edit and Edit Plus pipelines.
- Enable optional Cache-DiT on supported eager FLUX.1, MiniMax-H3 and Wan pipelines. Add MindIE-SD attention options and configurable VAE decode precision for supported video models.
- Submit MiniMax-H3 video jobs through `xllm serve`, inspect progress and cancel queued or running jobs.

### KV Cache and Distributed Serving

- Enable prefix reuse for virtual KV blocks and host offload for virtual caches and linear attention states. Reclaim memory under pressure and invalidate prefixes before releasing virtual pages.
- Use `--enable_shared_kv_cache=true` to share a physical pool across full attention, linear states and compatible MTP drafts on supported Qwen hybrid models.
- Connect Global KV Store to an LMCache server or Mooncake. Add Mooncake prefetch for linear states and configurable KV splitting across context-parallel ranks.
- Support Ascend Fabric transfers between device and host, with host KV reuse across data-parallel groups on one machine in supported configurations.
- Extend Python vision-language serving with batched text preprocessing, expert load balancing, speculative decoding and prefill/decode (PD) handoff. Isolate KV transfer failures by request.

### Decoding and Request Processing

- Share target verification with ordinary decode and extend KV capacity graphs to ordinary Python decoding. Reuse graph buffers and update captured attention tasks before replay.
- Add lookahead prefix hashing for Eagle3 and load DeepSeek-V4 MTP drafts in Python. Correct MTP draft positions, KV slots and accepted-prefix handling across prefill and decode.
- Use Rust MiniJinja for Jinja chat templates and select Fastokens automatically for compatible tokenizers. Reduce prompt copies and batch token ID transfers.
- Accept a positional model path in `xllm serve` and align HTTP chat routing and tool handling across backends.

### Build and Packaging

- Split Ascend images into runtime, release and development targets. The ARM64 release images use CANN 9.3, Python 3.12 and PyTorch 2.10 and start `xllm serve` by default.
- Package Ascend operators and Triton binaries in `xllm-kernel`, include the native extension SDK in xLLM wheels and build the ATB customization plugin from source.
- Adopt upstream Mooncake 0.3.14 and cache vcpkg, Mooncake and Rust dependencies in development images.

### Upgrade Notes

- Replace `--enable_kvcache_store` and the individual `--store_*` flags with `--kv_store_config`. Enable prefix caching and set `--host_blocks_factor` above 1. See the [Global KV Store configuration](https://docs.xllm-ai.com/en/features/global_kvcache/#kv_store_config) for backend-specific settings.
- With a draft checkpoint, omitting `--num_speculative_tokens` lets DFlash and DFlash2 use the checkpoint block size minus one and DSpark use the full block size. Set it to `0` to disable speculative decoding explicitly.
- For MiniMax-H3, Wan I2V, FLUX and Qwen Image Edit, omit `--backend` and use `--model_impl=python`. xLLM detects the diffusion pipeline from the checkpoint. The corresponding LibTorch pipelines have been removed.
- Remove beam-search and xlite settings from launch configurations. Legacy ATB-based model implementations and native DFlash2 have been retired. Use the Python executor for DFlash2.
- Check deployments that relied on removed models, including Phi-3, RWKV-7-World, LongCat-Image, LongCat-Image-Edit, LongCat-AudioDiT, JoyAI ASR, JoyAI LLM Flash and JoyImage Edit Plus.

**Full Changelog** [v0.12.0...v0.13.0](https://github.com/xLLM-AI/xllm/compare/v0.12.0...v0.13.0)

# Release xllm 0.12.0

## **Major Features and Improvements**

### Highlights

- **GLM-5.3 and GLM-5.3-Flash**: expand NPU inference with Python models, KDA attention, compressed KPool caches, MTP and DFlash2 decoding, and additional parallel serving configurations.
- **Qwen3.8**: add Python multimodal inference and MTP, DFlash2, and DSpark decoding; improve Qwen prefill with FlashComm1, MMRS, and fused GDN operators.
- **Elastic virtual KV cache**: grow and reclaim physical backing on demand, admit requests against live memory capacity, and support co-located MTP with separate KV-cache and weight VMM controls.
- **Serving compatibility**: extend OpenAI-compatible sampling controls and improve OpenAI and Anthropic request validation, streaming, usage reporting, and tool handling.
- **Developer tooling**: introduce the standalone `xllm-kernel` package, expand Ascend online profiling, and improve NPU wheel packaging and build workflows.

### Model Support

#### NPU

- Add GLM-5.3-Flash Python inference with eager execution and ACLGraph decode, KDA kernels, compressed KPool cache management, and fused compression and indexer operators.
- Add GLM-5.3 Python MTP and DFlash2 support, GLM-5.3-Flash MTP and DFlash2 support, and direct loading of Flash MTP weights from native checkpoints.
- Extend GLM serving with prefill context parallelism, decode context parallelism, expert parallelism, and GLM-5.3 MTP in disaggregated prefill/decode (PD) deployments, according to model-specific configuration support.
- Add Qwen3.8 Python image and video inference, plus MTP, DFlash2, and DSpark decoding. Extend Qwen3.5 Python execution with data parallelism, MoE expert parallelism, and decode context parallelism.
- Extend the DeepSeek-V4 Python implementation with CSA/HCA attention, MTP and DSpark models, checkpoint weight aliases, and context/data parallel execution paths.
- Add Eagle3 support for Kimi-K2.5 and vision-language models, and support Eagle3.1 drafts exported in the `speculators` format.
- Extend GLM-5.2 with INT8 indexer caching, INT8 SFA KV caching on the C++ path, packed C8 KV layouts, MegaMoE execution, and attention data-parallel weight sharding.

#### MLU and CUDA

- Add native GLM5-Next inference on MLU with KDA and KPool layers; extend DCP indexer and cache-transfer support and optimize GLM DCP kernels.
- Add compressed-tensors W8A8 checkpoint loading on MLU.
- Add Phi-3 mini 4K inference on CUDA with native fused checkpoint loading and tensor-parallel weight handling.

#### Multimodal and Diffusion

- Add MiniMax-H3 inference with video and audio autoencoders, media processors, and diffusion scheduling.
- Add JoyAI ASR speech recognition with audio preprocessing and Python model execution.
- Improve DiT request serialization, media transport, and scheduler wakeups; preserve audio outputs across independent worker routes.

### Speculative Decoding

- Add throughput-aware MTP draft-step selection using startup calibration and observed prefix acceptance.
- Add asynchronous adaptive target verification for DSpark and MTP, including Draft5/7 configurations and greedy, random, or mixed target sampling on supported execution paths.
- Extend Python DSpark verification to recurrent targets with packed fused GDN kernels, and improve sliding-window attention handling for block drafts.
- Expand prewarmed target/draft batch and KV-capacity coverage, support no-padding Python ACLGraph decode, and admit only execution shapes covered by warmup.
- Improve MTP target sampling semantics for minimum output length, seeded generation, bad-word constraints, and token penalties in supported LLM configurations.
- Correct speculative acceptance accounting to use actual verification results and exclude resampled tokens and warmup batches.

### KV Cache and Distributed Serving

- Add independent `enable_vmm_kvcache` and `enable_vmm_weights` controls on NPU. Elastic VMM grows physical pages on demand and releases idle backing while preserving execution headroom.
- Support virtual KV caches for co-located MTP target/draft models, including different KV widths. Hybrid recurrent states remain resident outside the virtual KV page pool.
- Add virtual-memory PD push/pull transfers for fixed resident pools, MLA-aware page geometry, and BF16 index-cache allocation.
- Extend Python hierarchical KV caching and Mooncake integration, including SSD offload, heterogeneous PD cache topologies, and asynchronous cache-event publication and recovery.
- Add native HTTP integration with xLLM Service for PD serving; improve metadata validation, worker registration, response routing, and per-DP-group prefill token budgets.
- Improve cache-pressure scheduling, capacity admission, preemption restore ordering, and worker/cache teardown.

### API and Observability

- Extend sampling with `min_p`, `seed`, `min_tokens`, `logit_bias`, `allowed_token_ids`, and `bad_words`, subject to backend and execution-mode support. Align penalty, stop-token, temperature, and logprob semantics and validate unsupported requests explicitly.
- Improve OpenAI-compatible model metadata, system fingerprints, explicit stop reasons, response usage, streaming, and concurrency-admission errors.
- Improve Anthropic-compatible messages, token counting, tool-schema ordering, tool choice, request validation, and streaming response handling.
- Add server time-to-first-token metrics that include request preprocessing, alongside multimodal preprocessing and encoder-cache metrics.
- Extend online profiling on Ascend with `torch_npu.profiler` and CANN backends, per-worker trace collection, and Perfetto-compatible exports.

### Performance, Build, and Documentation

- Reduce request-path overhead through parallel prompt encoding, batched tokenization, faster streaming decode, fewer chat-template copies, direct shared-memory serialization, and reusable batch buffers.
- Optimize GLM MLA preprocessing, RoPE reuse, multi-stream DSA execution, KDA projection/convolution/gating, KPool compression, and fused MoE execution.
- Optimize Qwen prefill with FlashComm1, MMRS, grouped GDN projections, MegaGDN/MegaMoE integration, and fused sigmoid multiplication. Accelerate CUDA logits filtering with exact radix selection.
- Reduce Python ACLGraph memory retention and redundant communication copies; run NPU collectives on the caller's stream and use event-driven scheduler waits.
- Introduce `xllm-kernel` with operation contracts, implementation registration, preparation-time selection, and independent numerical validation and benchmarking.
- Bundle NPU operators and required runtime libraries in wheels, preload bundled operators consistently, and improve TensorPipe, linker, and Ascend build compatibility.
- Separate product compilation from unit-test builds, propagate build-job limits to operators, and improve ccache reuse. The optional xlite backend is disabled by default.
- Expand bilingual API, deployment, profiling, kernel-development, virtual-memory, and xLLM Service documentation.

### Bugfix

- Fix MTP draft positions, hidden-state reuse, committed KV restoration, recurrent-state ownership, and multimodal input/cache layouts; keep VLM draft models on the LLM backend.
- Fix ACLGraph admission at KV-history boundaries, data-parallel layout reuse, sparse index-cache writes, warmup bucket coverage, and graph-output lifetimes.
- Fix virtual-memory over-reservation, physical-page lifetime, initialization ordering, retry behavior, and aggregate KV-capacity checks.
- Fix PD output metadata, transfer completion and cleanup, prefix-cache identities, decode reservation release, and shutdown ordering.
- Fix rejection-sampling gather index types, TileLang infinity masks, large routed-MoE batches, and Qwen multimodal position handling.
- Fix shared-memory polling-thread shutdown, NPU/Python teardown ordering, and packaged multimodal/operator loading.

### Upgrade Notes

- Replace `enable_opt_validate_probs` and the intermediate `draft_sampling_mode` setting with `enable_probabilistic_draft`. Draft proposals now default to greedy selection; set `enable_probabilistic_draft=true` for probabilistic drafts on supported algorithms.
- Replace `enable_adaptive_speculative_decode` and `enable_adaptive_spec_prune` with `enable_adaptive_target_verify`; related verification settings now use the `adaptive_target_verify_*` prefix. Use `enable_adaptive_draft_step` / `adaptive_draft_step_config` for MTP draft depth. The two adaptive controls cannot be enabled together; update both CLI arguments and JSON configuration.
- Migrate virtual-memory configuration to `enable_vmm_kvcache`, `enable_vmm_weights`, and `worker_memory_master_node_addr`; legacy xtensor aliases have been removed. PD transfers require a fixed resident VMM pool. Quantized KV caches, host offload, and speculative PD serving are not supported with virtual KV caches.
- Legacy PD-OOC co-location and asynchronous RL pause/resume, deep-sleep, and weight-reload interfaces have been removed.
- Review monitoring queries that used removed derived speculative gauges; acceptance statistics now come from verification counters.
- Standard NPU wheels include the bundled xLLM operators. xlite remains opt-in and requires a separately available runtime. Building or installing the product no longer automatically builds and runs unit tests; use the explicit test command when needed.

**Full Changelog**: [v0.11.0...v0.12.0](https://github.com/xLLM-AI/xllm/compare/v0.11.0...v0.12.0)

# Release xllm 0.11.0

## **Major Features and Improvements**

### Model Support

#### NPU
- Support DeepSeek-V4 PD disaggregation, prefill context parallelism, FlashComm1 sequence parallelism, and host/device prefix cache (SWA + C4 + C128).
- Support DeepSeek-V3.2 and GLM-5.2 W8A8 PyTorch adaptation, GLM-5.2 DSA top-k sharing, cache elision, and Mooncake PD.
- Support KIMI-K25 W4A8 with ACL graph.
- Support Qwen3.5 / Qwen3.6 with MegaMoE kernel, MegaChunkGDN fused operator, FlashComm1 + MMRS fusion, gated-delta layers, and heterogeneous PD disaggregation.
- Support Ascend950 attention, paged KV cache, TileLang, and causal convolution.
- Support Flux2 text encoder, DiT, and VAE, and W8A8 dynamic quantization for QwenImageEdit / Wan2.2 DiT models.
- Support Wan2.2 pipeline with distill I2V, laser attention, RainFusion sparse attention, fused RoPE / norm operators, and single-NPU rolling weight load.
- Support QwenImageEditPlus, joy-image-edit-plus, and DFlash block-diffusion speculative decoding.

#### CUDA
- Support RWKV-7-World model.
- Support Cola-DLM model.
- Support MiMo-MTP model and DeepSeek / Qwen3.5 Triton kernels.
- Support embedded-python model executor for Qwen3.

#### MLU
- Support DeepSeek-V4 attention layers, MoE, selected-MoE DP path, and MTP.
- Support Qwen3.5 gated-delta layers, kernels, Triton JIT, MTP, and prefill context parallelism for GLM-5.2.
- Support linear prefix cache and host KV cache transfer primitives.

#### DCU
- Support DeepSeek-V2, DeepSeek-V3 FP8 W8A8, MiniMax-M2.7 Channel FP8, MiMo-MTP, and Qwen3.5.
- Support Flux image generation, Mooncake disaggregated PD, and PD-OOC.

#### MUSA
- Support Moore Threads MUSA platform, including graph executor, FP8 / MoE / sampling kernels, and Qwen3.5 dense-model layers.

### Feature
- Add embedded-python model executor with NPU aclgraph backend, TP, and ProcessGroupHCCL, plus separated platform backends.
- Add auto-tuning xLLM server configuration, an enhanced command-line interface, and an experimental unified launch method for online and offline services.
- Add CLI-over-JSON gflags precedence, JSON config import/export, and config-struct-based flag initialization.
- Add EPLB expert rebalancing with reliable runtime lifecycle, load aggregation, and configurable placement policies.
- Support `trace_id` as `x-request-id`, request-ID propagation through inference paths, and asynchronous verbose request-trace logging.
- Support `include_stop_str_in_output` and OpenAI-style integer-array prompts for completions.
- Add in-batch prefix cache, PD-aware / DP-aware graph warmup, and device prefix cache in PD-disaggregated mode for DSV4 and Qwen3.5.
- Add a linear-state prefix cache subsystem (hash primitives, block manager, scheduler plumbing, restore, and capacity estimation) with VLM linear-state prefix cache support.
- Add multimodal processor cache, custom headers for the multimodal downloader, and VLM embedding support in offline inference.
- Add RL deep-sleep for co-located training and pause/resume for fully async RL.
- Add speculative-decoding per-token latency metrics and MTP support across NPU / MLU / DCU / CUDA.
- Add DiT SP+TP parallelism, CFG parallelism, VAE parallelism, and configurable QwenImageEdit VAE size.
- Improve speculative decoding by overlapping MTP graph updates, eliminating validate-to-draft bubbles, and skipping greedy token broadcasts.
- Optimize NPU execution with GammaAddRmsNorm / fused LayerNorm integration, HCCL AIV small-tensor communication, cached device-side scalars, and H2D sync-bubble elimination.
- Optimize Qwen3.5 causal-conv1d, MegaChunkGDN, prefill projection, and MoE all-reduce overhead.
- Support CANN aclnn operators for ATB layers, ACL-graph decode double buffering, and event-driven recommendation scheduling.
- Add MaCa and additional platform-compatibility layers, and promote `xllm_atb_layers` to main.

### Bugfix
- Separate greedy and probabilistic speculative draft proposals for rejection sampling. **Migration:** the `enable_opt_validate_probs` flag (and its intermediate successor `draft_sampling_mode`) is removed and replaced by the `enable_probabilistic_draft` bool flag; startups passing either old flag abort as an unknown flag. The draft now defaults to greedy proposals — the emitted token distribution is unchanged, but the speculative acceptance rate differs from the previous temperature-following draft on `temperature > 0` workloads; set `enable_probabilistic_draft=true` (MTP / DSpark / DFlash2 / Eagle3, including reduced-vocab `d2t` Eagle3) to restore the prior probabilistic draft.
- Fix MTP correctness under asynchronous execution, including cross-TP-rank state divergence, TPOT latency accounting, DP synchronization, overlap input preparation, and acceptance-rate regressions.
- Fix DeepSeek-V4 MTP hidden-state flow, schedule-overlap, and multi-device MTP input handling.
- Fix Qwen3.5 DP empty-shard crashes, causal-conv decode, W8A8 weight loading, and quant weight loading on MLU.
- Fix prefix-cache propagation across PD, prefix-cached block skipping during KV transfer, and KV-cache completion guards.
- Fix graph-capture issues including padded decode CUDA-graph metadata, MLU graph linear-state padding, and graph-prepare stream waits.
- Fix multimodal data races in parallel batch building, DiT image precision during resize, and Qwen2.5-VL M-RoPE handling.
- Fix NPU Python runtime device pinning and initialization for standalone C++ tests, and multi-node worker address selection.
- Fix build and CI issues around CUDA 13, recursive submodule checks, Mooncake dependencies, and `bdist_wheel` packaging.
- Fix service and API reliability including empty tool-call omission, OpenAI named tool choice, streaming, `ignore_eos` behavior, and health-report responses.

# Release xllm 0.10.0

## **Major Features and Improvements**

### Model Support

#### NPU
- Support DeepSeek-V4 model.
- Support KIMI-K25 model.
- Support MiniMax-M2.7 model.
- Support JoyAI-LLM-Flash model.
- Support QwenImageEditPlus model.
- Support Qwen3-VL video inference.

#### CUDA
- Support Qwen3-MoE model.
- Support MiMo-7B-Base model.
- Support LongCat-AudioDiT model.

#### MLU
- Support DeepSeek-V4 model.
- Support Qwen3.5 model.
- Support OxygenVLM model.
- Support Flux model.

### Feature
- Support CANN 9.0.0 toolkit and torch_npu 2.9.0 for NPU devices.
- Support DCU backend.
- Support Torch 2.10.0 + CUDA 13.0 builds.
- Update the MLU container to version 26.04.
- Support xLLM service Anthropic PD protocol and improve Anthropic tool-call compatibility.
- Support online profiling.
- Support Python-based startup for online and offline services.
- Support importing and exporting xLLM server startup flags through JSON config files.
- Support cached token usage in responses and `best_of_n` in normal and disaggregated PD modes.
- Support pause and resume for fully async RL.
- Support offline speculative decoding and graph mode in offline inference.
- Support multi-priority scheduling for PD disaggregation and prefix-cache-aware PD chunk budgeting.
- Support namespace prefixes and optional authentication for etcd keys.
- Add typed brpc handlers for API service endpoints and improve xLLM server startup routing.
- Add encoder cache and request-transfer parallelization for multimodal models.
- Support prefix cache for multimodal models and embedding interfaces for generate VLM models.
- Add REC enhancements, including OneRec XAttention on NPU, REC XAttention for Qwen3-MoE on CUDA, constrained top-k sampling, beam-search `num_return_sequences`, extended item information, logprobs, and multi-item outputs.
- Add Wan2.2 text encoder, scheduler, TP parallelism, VAE, and `/v1/video/generation`.
- Improve KV cache internals with hybrid attention block manager, separated transfer logic, llmdatadist tensor registration, and centralized NPU allocation paths.
- Add persistent Triton NPU runtime binary cache and improve xllm_ops incremental build and CI cache behavior.
- Improve CUDA shared-memory tensor handling and add CUDA block-copy kernel support.
- Add more manual model loaders and support parsing dtype fields from model config.

### Bugfix
- Fix DeepSeek-V3.2 graph failures, prefix-cache starvation, and MLA option propagation in speculative paths.
- Fix Qwen3.5 / Qwen3.6 decode reshape, TileLang gating, causal-conv1d tiling with padded batches, and repeated weight adjustment.
- Fix NPU int4 MoE / torch communication initialization, prompt/context length limits, xattention accuracy, and offline TP initialization when selecting NPU kernel backend.
- Fix multimodal build breaks, header paths, encoder-cache linking, QwenImageEdit precision, and preprocessing accuracy.
- Fix MLU layer tests, MLU build issues, Mooncake PD paths, and local bind address handling.
- Fix CUDA and ILU build errors, chunked-prefill CUDA failures, and pipeline LongCat Image Edit compile failures.
- Fix service and API reliability issues including HTTP content types, console script metadata, brpc callback blocking, request cancellation/lifecycle shutdown, and model name extraction.
- Fix REC XAttention fallback, REC tokenizer forwarding, OneRec input copies, ND format preservation, and beam helper exposure for non-NPU builds.
- Fix build, CI, submodule cleanup, and release packaging issues around Triton NPU runtime assets and custom xllm math operator install paths.


# Release xllm 0.9.0

## **Major Features and Improvements**

### Model Support

#### NPU
- Support GLM-5 model.
- Support GLM4.7-Flash model.
- Support Qwen3-next model.
- Support OneRec model.
- Support Qwen3.5/Qwen3.5-MoE model.
#### CUDA
- Support LongCat-Image model.
- Support LongCat-Image-Edit model.
#### MLU
- Support DeepSeek-V3.2 W4A8 MoE model.
- Support GLM-5 W8A8 model.
#### ILU
- Support Qwen3-8B model.
- Support Qwen3-30B-MoE model.

### Feature
- Adapt NPU builds to CANN 8.5 and PyTorch 2.7.1.
- Support graph mode for the LLM part of VLM models on NPU devices.
- Support context parallelism for NPU DeepSeek-V3.2 / GLM-5.
- Support DeepSeek-V3.2 prefill sequence parallel on MLU devices.
- Support rolling weight loading and loading model weights with varied prefixes.
- Support dynamic and scalable multi-model serving.
- Support bidirectional remote-host to local-device KV cache transfer and batch offload.
- Support Qwen3 xattention on NPU devices.
- Support prefix cache for DeepSeek-V3.2.
- Support chunked prefill on CUDA devices.
- Support embedding interface for all generate LLM models.
- Support Anthropic Messages API.
- Support the new `v1/sample` interface.
- Support a single xLLM instance connecting to multiple xLLM services.
- Support startup progress bar, worker health check, and unified request statistics logging.
- Optimize Qwen3 MoE performance on NPU devices.
- Add CUDA Graph Executor and piecewise prefill graph.
- Support KV cache quantization on MLU devices.
- Add VMM-based allocators to reuse graph buffers and physical memory.
- Improve FP8 GEMM, fused RMSNorm, fused MoE, xattention, and activation kernel performance.

### Bugfix
- Support the new `compressed-tensors` FP8 config and fix Qwen2 prompt length.
- Fix Qwen3 MoE VL parameter settings on MLU devices.
- Fix Qwen VL issues on MLU devices and Qwen2.5 chunked-prefill accuracy on NPU.
- Fix DeepSeek tool-call, prefix-cache, DP/MTP, and PD-disagg related issues.
- Fix GLM-4.7 streaming function call issues and GLM detector stability issues.
- Fix graph mode, schedule overlap, KV cache, and REC multi-round stability issues.
- Fix multiple compile, link, env setup, and worker lifecycle issues.


# Release xllm 0.8.0

## **Major Features and Improvements**

### Model Support

#### NPU
- Support DeepSeek-v3.2 model.
- Support GLM4.7 model.
- Support GLM4.6Vmodel.
- Support GME-Qwen2-VL model.
- Support FluxControl model.
#### CUDA
- Support Qwen2/3 Dense model.
#### MLU
- Support DeepSeek-v3.2 model.
- Support Qwen2_5_vl/Qwen3_vl/Qwen3_vl_moe model.
#### ILU
- Support Qwen3-0.6B model.

### Feature
- Implement chunked prefill and prefix cache for Qwen3 MoE.
- Support GLM-4.6V model.
- Add wrappers for ATB and ACLNN fused operators.
- Optimize prefetch from kv cache store.
- Support Qwen2-VL & GME-Qwen2-VL model on npu device.
- Fix hang issue when enable schedule overlap.
- Add GLM-4.7 detector implementation and update tool call parser.
- Adapt hierarchy block manager for disagg PD.
- Support deepseek-v3.2-Exp for npu.
- Support acl_graph for qwen3/qwen3_moe.
- Support prefix cache for deepseek-v3/r1 models.
- Support disagg PD for MTP.
- Add mooncake kv cache transfer.
- Add GLM-4.7 support to reasoning detector registry.
- Support nd-to-nz continuous memory copy.
- Support RPC-based link/unlink for PD disaggregation.
- Support IntraLayerAddNorm, aclgraph, etc for DeepSeek V3.2.
- Add activation, norm and rope ops for cuda device.
- Support fused norm for Qwen3 and DeepSeek for cuda device.
- Build deepseek v2 decoder layer and related model files for mlu device.
- Support qwen2_5_vl/qwen3_vl/qwen3_vl_moe on mlu device.
- Add moe all2all kernels and deep ep layer on mlu device.
- Support deepseek mtp on mlu device.
- Support graph executor on mlu device.
- Support dp+ep moe and all2all computation on mlu device.
- Support parallelized shared experts in fused moe on mlu device.
- Support qwen3 0.6B model on iluvatar device.
- Add rec proto,service and utils for rec framework
- Support C api for llm inference.
- Add constrained decoding for generative recommendation.
- Add rec scheduler master and engine for rec framework.
- Add rec_type and onerec batch input builder for rec framework.
- Add onerec worker impl for rec framework.
- Add qwen3/LlmRec support in rec framework.

### Bugfix
- Resolve core dump of stream chat completion request when backend is VLM.
- Resolve duplicate content in multi-turn tool call conversations.
- Fix core dump issue triggered by client disconnection.
- Fix the memory leak issue in the completions interface.
- Fix wrong positions of validate input when enable MTP.
- Resolve kv_cache_num mismatch in ChunkedPrefill due to H2D block copy.
- Fix the missing index shape in the allocate kv cache transfer.
- Fix MiMo-VL weights loading crash on NPU device.
- Fix inaccurate metrics issue when enabling schedule overlap.
- Fix potential out-of-range and block leaks during deallocate in D2H copy.
- Fix allocation failure in HierarchyBlockManagerPool::allocate.
- Fix deepseek accuracy issues with prefix cache enabled.
- Resolve Deepseek execution failure caused by invalid input.
- Fix DeepSeek failing to run when enabling DP.
- Fix the rate_limit bug for stream and non-stream request in PD disagg and refactor some callback logics.
- Correct attn mask when prefix cache and MTP are both enabled in deepseek.
- Correct precision loss when enabling prefixcache with disagg pd.
- Fix incorrect async implementation in rerank interface.
- Fix acl_graph_executor not handling q_cu_seq_lens parameter for deepseekv3.2.
- Fix precision issue when enabling MTP in PD disaggregation mode.
- Fix mrope calculation in the multimodal situation.
- Fix core dump of large beam width.


# Release xllm 0.7.0

## **Major Features and Improvements**

### Model Support

- Support GLM-4.5.
- Support Qwen3-Embedding.
- Support Qwen3-VL.
- Support FluxFill.

### Feature
- Support MLU backend, currently supports Qwen3 series models.
- Support dynamic disaggregated PD, with dynamic switching between P and D phases based on strategy.
- Support multi-stream parallel overlap optimization.
- Support beam-search capability in generative models.
- Support virtual memory continuous kv-cache capability.
- Support ACL graph executor.
- Support unified online-offline co-location scheduling in disaggregated PD scenarios.
- Support PrefillOnly Scheduler.
- Support v1/rerank model service interface.
- Support communication between devices via shared memory instead of RPC on a single machine.
- Support function call.
- Support reasoning output in chat interface.
- Support top-k+add fusion in the router component of MoE models.
- Support offline inference for LLM, VLM, and Embedding models.
- Optimized certain runtime performance.

### Bugfix
- Skip cancelled requests when processing stream output.
- Resolve segmentation fault during qwen3 quantized inference.
- Fix the alignment of monitoring metrics format for Prometheus.
- Clear outdated tensors to save memory when loading model weights.
- Fix attention mask to support long sequence requests.
- Fix bugs caused by enabling scheduler overlap.

# Release xllm 0.6.0

## **Major Features and Improvements**

### Model Support

- Support DeepSeek-V3/R1.
- Support DeepSeek-R1-Distill-Qwen.
- Support Kimi-k2.
- Support Llama2/3.
- Support Qwen2/2.5/QwQ.
- Support Qwen3/Qwen3-MoE.
- Support MiniCPM-V.
- Support MiMo-VL.
- Support Qwen2.5-VL .

### Feature

- Support KV cache store.
- Support Expert Parallelism Load Balance.
- Support multi-priority on/offline scheduler.
- Support latency-aware scheduler.
- Support serving early stop.
- Optimize ppmatmul kernel.
- Support image url input for VLM.
- Support disaggregated prefill and decoding.
- Support large-scale EP parallelism.
- Support Hash-based PrefixCache matching.
- Support Multi-Token Prediction for DeepSeek.
- Support asynchronous scheduling, allowing the scheduling and computational pipeline to execute in parallel.
- Support EP, DP, TP model parallel.
- Support multiple process and multiple nodes.

### Docs

- Add getting started docs.
- Add features docs.

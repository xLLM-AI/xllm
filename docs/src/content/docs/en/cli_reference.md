---
title: "Service Startup Parameters"
sidebar:
  order: 100
---

xLLM uses gflags to manage service startup parameters. `--model <PATH>` is the only required flag. For native configuration, explicitly supplied command-line flags override JSON configuration values, which override compiled defaults. The tables below are grouped by the Config classes in `/xllm/core/framework/config`, with one Config per section. The `ConfigJsonUtils` section contains the common JSON config-file flags.

## ConfigJsonUtils

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `config_json_file` | `string` | `""` | Path to a JSON config file. For native configuration, explicit command-line flags take precedence over file values. |
| `enable_dump_config_json` | `bool` | `false` | Whether to dump the resolved startup config as JSON. |
| `dump_config_json_file` | `string` | `"xllm_config.json"` | Path to write the resolved startup config as JSON. Used only when `enable_dump_config_json=true`. |

## ServiceConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `host` | `string` | `""` | Host name or IP for the bRPC server. |
| `port` | `int32` | `8010` | Port for the bRPC server. |
| `enable_cpu_affinity` | `bool` | `true` | Bind each serving process and its threads before runtime initialization. Set to `false` to preserve the inherited CPU affinity. |
| `cpu_affinity` | `string` | `""` | JSON array with one nonempty CPU ID list per global `node_rank`, e.g. `[[0,1],[2,3]]` for two ranks. IDs must be allowed by the process's inherited CPU affinity. On NPU, an empty string selects device-local CPUs automatically and divides shared CPU ranges among local ranks. Ignored when `enable_cpu_affinity=false`. |
| `rpc_idle_timeout_s` | `int32` | `-1` | Close the connection when there are no read/write operations during the last `rpc_idle_timeout_s` seconds. `-1` waits indefinitely. |
| `rpc_channel_timeout_ms` | `int32` | `-1` | Maximum bRPC Channel duration in milliseconds. `-1` waits indefinitely. |
| `max_reconnect_count` | `int32` | `40` | Maximum number of reconnect attempts from a worker to a server. |
| `num_threads` | `int32` | `8` | Number of threads used to process requests. |
| `max_concurrent_requests` | `int32` | `200` | Maximum number of concurrent requests the xLLM instance can handle. Set to `0` for no limit. |
| `num_request_handling_threads` | `int32` | `4` | Number of threads for handling input requests. |
| `num_response_handling_threads` | `int32` | `4` | Number of threads for handling responses. |
| `health_check_interval_ms` | `int32` | `3000` | Worker health-check interval in milliseconds. |

## ModelConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `model_id` | `string` | `""` | Hugging Face model name, not a path. |
| `model` | `string` | `""` | Hugging Face model name or model path. |
| `backend` | `string` | `""` | Backend model type: `llm` for text-only models, `vlm` for multimodal models, or `dit` for diffusion models. |
| `task` | `string` | `"generate"` | Model task, for example `generate`, `embed`, or `mm_embed`. |
| `enable_engram_host_offload` | `bool` | `true` | Store DeepSeek-V4.1 Ascend INT8 Engram tables in host memory shared by local DP peers. Prefer huge pages and prefetch the TP-gathered embeddings on an auxiliary stream. |
| `enable_return_embedding_modality_tags` | `bool` | `false` | Whether full sequence embeddings include per-token modality tags. |
| `limit_image_per_prompt` | `int32` | `8` | Maximum number of images per prompt. Only applies to multimodal models. |
| `max_encoder_cache_size` | `int64` | `0` | Maximum GPU/NPU memory size in MB for the encoder cache per worker. `0` disables the encoder cache. |
| `reasoning_parser` | `string` | `""` | Reasoning parser, for example `auto`, `glm45`, `glm47`, `glm5`, `qwen3`, `qwen35`, or `deepseek-r1`. |
| `tool_call_parser` | `string` | `""` | Tool-call parser, for example `auto`, `qwen25`, `qwen3`, `qwen35`, `qwen3_coder`, `kimi_k2`, `deepseekv3`, `deepseekv32`, `deepseekv4`, `deepseekv41`, `glm45`, `glm47`, or `glm5`. |
| `enable_qwen3_reranker` | `bool` | `false` | Whether to enable the Qwen3 reranker. |
| `flashinfer_workspace_buffer_size` | `int32` | `134217728` | Reserved FlashInfer workspace buffer for intermediate attention results in split-k attention. Default is 128 MiB. |
| `enable_return_mm_full_embeddings` | `bool` | `false` | Whether VLM models return ViT embeddings and sequence embeddings. |
| `mm_allowed_media_origins` | `string` | `"{}"` | Allowed HTTP origins for online media and the request headers for each origin, e.g. `{"http://media.example.org":{}}`. Inline media works with the default. Local files are available in offline inference. Online requests can override headers configured for their origin. Other request headers are rejected. |
| `mm_download_headers` | `string` | `""` | Default download headers for offline media. Configure online headers per origin with `mm_allowed_media_origins`. |
| `use_audio_in_video` | `bool` | `false` | Whether to decode both audio and video when the input is a video. |
| `audio_max_upload_file_mb` | `int32` | `25` | Maximum speech-to-text audio upload size in MiB. Must be positive. |
| `audio_max_decode_duration_s` | `int32` | `600` | Maximum decoded speech-to-text audio duration in seconds. `0` disables the limit. |

## LoadConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `enable_vmm_weights` | `bool` | `false` | Enable VMM for model weights. Independent of `enable_vmm_kvcache`. NPU only. |
| `enable_rolling_load` | `bool` | `false` | Stream DiT layer weights through a fixed number of HBM slots. NPU only. |
| `rolling_load_num_cached_layers` | `int32` | `2` | Number of decoder layer weight slots to keep in HBM when `enable_rolling_load=true`. |
| `rolling_load_num_rolling_slots` | `int32` | `-1` | Number of rolling slots used by decoder rolling load. Fixed slots are `rolling_load_num_cached_layers - rolling_load_num_rolling_slots`. `-1` means auto, `min(2, preload_count)`. Must be in `[-1, rolling_load_num_cached_layers]`. |

## KVCacheConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `block_size` | `int32` | `128` | Number of slots per KV Cache block. |
| `max_cache_size` | `int64` | `0` | Maximum KV Cache size in bytes. With virtual memory, caps the shared KV/weight pool. `0` leaves the explicit byte ceiling unset and derives capacity from available memory. |
| `max_memory_utilization` | `double` | `0.8` | Fraction of device memory used for model inference, including model weights and KV Cache. Must be in `(0, 1]` for physical KV Cache and fixed VMM. Elastic VMM ignores this ratio during startup sizing, arena reservation, and physical growth; capacity follows live available memory and observed execution headroom. |
| `kv_cache_dtype` | `string` | `"auto"` | KV Cache format. `auto` aligns with model dtype; `int8` retains its existing MLU/NPU support. CUDA Python Executor on SM90 additionally supports resident `fp8_e4m3` pages; GDN states retain their original dtypes. Native FP8 uses FA3 for packed prefill and XQA for decode, with block sizes of 16, 32, 64 or 128. Native FP8 requires VMM to be disabled. The checkpoint's `config.json` can provide fixed, positive normal FP32 dequantization scales in `quantization_config.kv_cache_scales` (for example, `{"k": 0.125, "v": 0.5}`). Each omitted scale defaults to 1.0. |
| `indexer_cache_dtype` | `string` | `"auto"` | Indexer cache dtype for models with an indexer cache. Supported values are `auto` and `int8`. `auto` aligns with model dtype and disables indexer cache quantization. `int8` enables INT8 indexer cache quantization. |
| `enable_prefix_cache` | `bool` | `true` | Whether to enable prefix cache in the block manager. See [Prefix Cache](/en/features/prefix_cache/). |
| `enable_swa_bounded_replay` | `bool` | `true` | Run DeepSeek-V4.1 Python decoder prefill on each request's prompt tail with local device KV. With prefix caching enabled, also replay the encoder window when Block KV hits and SWA KV misses. |
| `kv_events_config` | `string` | `""` | KV residency event publisher configuration as a JSON object string. An empty string disables reporting. See the fields and example below. |
| `enable_in_batch_prefix_cache` | `bool` | `false` | Whether to cache admitted prefill full blocks into the prefix cache so that later requests in the same batch can share them. |
| `max_linear_state_cache_slots` | `int64` | `0` | Maximum number of active linear-attention state cache slots. `0` derives an automatic capacity from the available KV Cache budget. |
| `xxh3_128bits_seed` | `uint32` | `1024` | Default XXH3 128-bit hash seed. |
| `enable_vmm_kvcache` | `bool` | `false` | Enable VMM for KV Cache. Independent of `enable_vmm_weights`; `false` uses the original physical KV Cache implementation. NPU only. |
| `enable_shared_kv_cache` | `bool` | `false` | Share one fixed physical arena between target Full KV, Linear state extents and compatible Full-only MTP draft KV. Target and draft use separate bank views with the same final page indices; Linear state can reuse space in draft banks. Draft Full row geometry must match the target, and draft layers must fill whole companion banks. Native NPU Torch Qwen hybrid execution remains limited to ordinary eager decoding. The Python path supports eager/chunked prefill, ACL decode/verify and ordinary Qwen3.5/3.8 MTP. |
| `vmm_elastic` | `bool` | `true` | When either VMM flag is enabled, grow active logical slots and physical backing on demand, and release idle backing. `false` uses a fixed resident pool. |
| `vmm_memory_reserve_bytes` | `int64` | `0` | Additional device memory to keep free when elastic virtual memory grows, in bytes. Supplements runtime execution headroom; must be nonnegative. |
| `vmm_startup_timeout_ms` | `int32` | `120000` | Positive timeout in milliseconds applied separately to the master's node-registration wait and each non-master's physical-pool readiness wait during VMM startup. Independent of per-request RPC timeouts; each wait has its own timer. |
| `phy_page_granularity_size` | `int64` | `2097152` | Granularity size of one physical page in bytes, default 2 MiB, for continuous KV Cache. |

### kv_events_config

The following fields belong to the JSON object in `kv_events_config`:

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `publisher` | `string` | `"zmq"` | Publisher type. Currently only `zmq` is supported. |
| `endpoint` | `string` | Required | Base ZeroMQ publish address for vLLM-style KV events, for example `tcp://*:5557`. Must be a nonempty TCP address. |
| `replay_endpoint` | `string` | `""` | Base ZeroMQ address for snapshot recovery requests, for example `tcp://*:6557`. An empty string disables this endpoint. Recovery replies contain the current full snapshot and its matching live stream sequence. |
| `motor_pool_endpoint` | `string` | `""` | Base ZeroMQ publish address for Motor local Host copy confirmation events, for example `tcp://*:7557`. An empty string disables this stream. |
| `topic` | `string` | `""` | Published ZeroMQ topic. Consumer subscription filters must match this topic. |
| `hwm` | `int32` | `10000` | ZeroMQ send queue high-water mark in messages. Must be positive. |
| `snapshot_interval_seconds` | `int32` | `60` | Interval between periodic full residency snapshots, in seconds. Must be positive. |

Each DP rank uses the base TCP port plus `dp_rank`. The event, replay and Host confirmation port ranges must not overlap, and every port must be between `1` and `65535`. For example, with DP=2 and `endpoint=tcp://*:5557`, the two ranks publish on `5557` and `5558`.

Add the following flag to an existing launch command to enable event publication and snapshot recovery:

```bash
--kv_events_config='{"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:6557"}'
```

Current support covers ordinary non-PD text inference with prefix caching enabled, flat KV layouts and local Host offload. Events describe the Device/Host residency of reusable prefix blocks; Host copies are advertised after successful copy acknowledgements. The publisher runs on a background thread. Multi-resource composite/linear-state layouts, multimodal inference, virtual-memory KV, PD separation and external KV stores are not yet supported.

## KVCacheStoreConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `prefetch_timeout` | `uint32` | `0` | Stops issuing new KV Cache Store prefetch batches after the timeout and waits for in-flight batches; `0` waits indefinitely. |
| `prefetch_batch_size` | `uint32` | `2` | Copy batch size for prefetching from KV Cache Store. |
| `layers_wise_copy_batchs` | `uint32` | `4` | Number of batches for layer-wise H2D copy. |
| `host_blocks_factor` | `double` | `0.0` | Host block factor, for example `host block num = host_blocks_factor * hbm block num`. |
| `enable_fabric_host_kv` | `bool` | `false` | Use Ascend Fabric H2D/D2H for Host KV. Requires an Ascend910_9382, Ascend910_9392 or Ascend910B2, the matching `xllm-kernel` package, reserved 2 MiB HugeTLB pages for payloads and controls, ND device storage with contiguous block rows and 32-byte-aligned copy units (one history row for Conv checkpoints), and `host_blocks_factor > 1`. With Store disabled, Workers on one host in the same IPC namespace share one Host block allocator and one payload per distinct KV shard. Control slots and device mappings remain per Worker. |
| `enable_fabric_prefill_offload` | `bool` | `true` | Write Fabric Host KV during prefill as model layers finish. Disable to copy completed blocks in bulk. |
| `enable_kvcache_store` | `bool` | `false` | Whether to enable KV Cache Store. |
| `store_backend` | `string` | `"mooncake"` | Global KV storage backend. Currently supports `mooncake`. |
| `store_protocol` | `string` | `"tcp"` | KV Cache Store protocol, for example `tcp` or `rdma`. |
| `store_rdma_devices` | `string` | `""` | Comma-separated RDMA HCAs for the embedded xLLM Store client. Empty means Mooncake auto-discovery. |
| `store_master_server_address` | `string` | `""` | Store master address. Use `IP:Port` in standalone mode or `etcd://IP:Port;IP:Port;...` in etcd-backed HA mode. |
| `store_metadata_server` | `string` | `""` | Address of the KV Cache Store metadata service. |
| `store_local_hostname` | `string` | `""` | Local host name of the KV Cache Store client. |
| `enable_control_h2d_block_num` | `bool` | `false` | Whether to control the number of H2D copy blocks. |

## SchedulerConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `max_tokens_per_batch` | `int32` | `10240` | Maximum number of tokens per batch. |
| `max_seqs_per_batch` | `int32` | `200` | Maximum number of sequences per batch. |
| `enable_schedule_overlap` | `bool` | `false` | Whether to enable schedule overlap, also known as asynchronous scheduling. See [Async Scheduling](/en/features/async_schedule/). |
| `prefill_scheduling_memory_usage_threshold` | `double` | `0.95` | Memory usage threshold during prefill scheduling. |
| `enable_chunked_prefill` | `bool` | `true` | Whether to enable chunked prefill. |
| `max_tokens_per_chunk_for_prefill` | `int32` | `-1` | Maximum number of tokens per prefill chunk. Negative values use `max_tokens_per_batch`; zero is invalid. |
| `chunked_match_frequency` | `int32` | `2` | Sequence prefix-cache match frequency. |
| `priority_strategy` | `string` | `"fcfs"` | Request priority strategy, for example `fcfs`, `priority`, or `deadline`. |
| `enable_mix_batch` | `bool` | `true` | Whether to run prefill and decode in the same batch. Forced to `false` when CP or MTP is active. |
| `aggressive_coeff` | `double` | `1.0` | Aggressive coefficient for MixScheduler urgency judgment. |
| `starve_threshold` | `double` | `1.0` | Starvation threshold coefficient for MixScheduler. |
| `enable_starve_prevent` | `bool` | `true` | Whether to enable anti-starvation behavior in MixScheduler. |
| `enable_dp_fair_token_budget` | `bool` | `true` | Whether to cap each DP group at `max_tokens_per_batch / dp_size` tokens per scheduling round on disaggregated PD PREFILL instances, floored at one prefill chunk. |
| `request_queue_size` | `int32` | `100000` | Capacity of the scheduler request queue. Requests arriving while the queue is full are rejected at admission. |

## ParallelConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `dp_size` | `int32` | `1` | Data parallel size for MLA attention. |
| `ep_size` | `int32` | `1` | Expert parallel size for MoE models. |
| `cp_size` | `int32` | `1` | Context parallel size. Backend and model support is required; `1` disables context parallelism. |
| `kv_split_size` | `int32` | `1` | KV Cache split width. `0` falls back to `cp_size` (legacy). `1` disables KV split: each CP rank stores the full KV and skips the prefix AllGather. Other K values (K divides `cp_size`) shard KV across K ranks while token-CP still uses `cp_size`. |
| `tp_size` | `int64` | `1` | Tensor parallelism size. Only used for DiT models. |
| `sp_size` | `int64` | `1` | Sequence parallelism size. Only used for DiT models. |
| `cfg_size` | `int64` | `1` | Classifier-free guidance parallelism size. Only used for DiT models. |
| `vae_size` | `int64` | `1` | VAE patch parallelism size. Only used for DiT models. |
| `communication_backend` | `string` | `"hccl"` | NPU communication backend, for example `lccl` or `hccl`. Uses `hccl` when DP is enabled. |
| `enable_mm_encoder_dp` | `bool` | `false` | Whether to enable encoder data parallelism for multimodal models. |
| `enable_multi_stream_parallel` | `bool` | `false` | Whether to enable computation/communication parallelism with two streams and two micro batches in the prefill stage. See [Multi-Stream Parallelism](/en/features/multi_streams/). |
| `micro_batch_num` | `int32` | `1` | Number of micro batches used for multi-stream parallelism. |

## EPLBConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `enable_eplb` | `bool` | `false` | Whether to enable expert parallel load balance. See [EPLB](/en/features/eplb/). |
| `redundant_experts_num` | `int32` | `1` | Number of redundant experts per device. |
| `eplb_update_interval` | `int64` | `1000` | EPLB update interval. |
| `expert_parallel_degree` | `int32` | `0` | Expert parallel degree. |
| `rank_tablefile` | `string` | `""` | ATB HCCL rank table file. |

## DistributedConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `master_node_addr` | `string` | `"127.0.0.1:19888"` | Master address for multi-node distributed serving, for example `10.18.1.1:9999`. |
| `worker_memory_master_node_addr` | `string` | `"127.0.0.1:19889"` | Rank 0 address where worker memory RPC servers register their endpoints, for example `10.18.1.1:9999`. Used only when virtual memory is enabled and `nnodes > 1`. |
| `nnodes` | `int32` | `1` | Number of multi-node nodes. |
| `node_rank` | `int32` | `0` | Rank of the current node. |
| `etcd_addr` | `string` | `""` | etcd address used to save instance metadata. |
| `etcd_namespace` | `string` | `""` | Optional etcd namespace prefix for all xLLM keys, for example `prod-a`. |
| `enable_service_routing` | `bool` | `false` | Whether to enable xLLM service routing. |
| `xservice_rpc_protocol` | `string` | `"baidu_std"` | Protocol used by `XServiceClient` to communicate with the service layer: `baidu_std` or `http`. Does not change P/D engine RPC or KV transfer protocols. |
| `xservice_address` | `string` | `""` | Direct HTTP service control address (`host:port`) for instance registration, heartbeats and metadata queries. Requires `xservice_rpc_protocol=http` and is mutually exclusive with `etcd_addr`. Per-request result callbacks use the service address supplied in the request. |
| `heart_beat_interval` | `double` | `0.5` | Heartbeat interval. |
| `etcd_ttl` | `int32` | `3` | Time to live for etcd keys. |

## DisaggPDConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `enable_disagg_pd` | `bool` | `false` | Whether to enable disaggregated prefill and decode execution. See [P-D Separation](/en/features/disagg_pd/). |
| `disagg_pd_port` | `int32` | `7777` | Listening port for the disaggregated PD bRPC server. |
| `instance_role` | `string` | `"DEFAULT"` | Instance role, for example `DEFAULT`, `PREFILL`, `DECODE`, or `MIX`. |
| `kv_cache_transfer_mode` | `string` | `"PUSH"` | KV Cache transfer mode, for example `PUSH` or `PULL`. |
| `transfer_listen_port` | `int32` | `26000` | Listening port for KV Cache Transfer. |
| `kv_push_dst_rotate` | `bool` | `false` | Rotate the destination-worker traversal order in `push_kv_blocks` per KV-split rank to spread incast across decode workers. |

## SpeculativeConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `draft_model` | `string` | `""` | Draft model path. See [MTP](/en/features/mtp/) for MTP usage. |
| `num_speculative_tokens` | `int32` | `-1` (unset) | Draft tokens per step. If CLI and JSON both leave it unset and a draft model path is provided, DFlash and DFlash2 infer `block_size - 1`, while DSpark uses its checkpoint block size directly. Explicit `0` disables speculative decoding. |
| `speculative_algorithm` | `string` | `"MTP"` | Speculative decoding algorithm. Supported values: `MTP`, `Eagle3`, `Suffix`, `DFlash`, `DFlash2`, `DSpark`. |
| `speculative_suffix_cache_max_depth` | `int32` | `64` | Maximum suffix-tree depth for suffix speculative decoding. |
| `speculative_suffix_max_cached_requests` | `int32` | `-1` | Maximum number of globally cached requests for suffix speculation. `-1` means unlimited; `0` disables it. |
| `speculative_suffix_use_tree_spec` | `bool` | `false` | Whether to use tree-based suffix speculation instead of path speculation. |
| `enable_probabilistic_draft` | `bool` | false | Drafts sample proposals from their distribution (emitting q for rejection sampling). The default is greedy argmax. Only `MTP`, `DSpark`, `DFlash2`, `Eagle3` support it. |

## ProfileConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `enable_profile_step_time` | `bool` | `false` | Whether to enable step-time profiling. |
| `enable_profile_token_budget` | `bool` | `false` | Whether to enable token-budget profiling. |
| `enable_latency_aware_schedule` | `bool` | `false` | Whether to use predicted latency for latency-aware scheduling. |
| `profile_max_prompt_length` | `int32` | `2048` | Maximum prompt length used for profiling. |
| `max_global_ttft_ms` | `int32` | `std::numeric_limits<int32_t>::max()` | Global TTFT threshold in milliseconds. |
| `max_global_tpot_ms` | `int32` | `std::numeric_limits<int32_t>::max()` | Global TPOT threshold in milliseconds. |
| `enable_profile_kv_blocks` | `bool` | `true` | Whether to generate KV Cache blocks for profiling. |
| `disable_ttft_profiling` | `bool` | `false` | Whether to disable TTFT profiling. |
| `enable_online_profile` | `bool` | `false` | Enable the online timeline endpoints (`/start_profile`, `/stop_profile`). Supports Ascend NPU and the documented profiling backends. |
| `profile_backend` | `string` | `"torch"` | Online profiling backend. `torch` (default) records CPU+NPU using torch_npu on Ascend, or CPU+CUDA using Kineto. `ascend` records native CANN data for export with msprof. `cuda` toggles the external nsys capture range. See [Profiling a Running Service](/en/dev_guide/online_profiling/) for deployment requirements. |
| `profile_dir` | `string` | `""` | Output directory for `torch` and `ascend` traces. Empty means the current working directory. |

## ExecutionConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `extension_impl` | `string` | `""` | Native extension implementation family for registered components, including models and executors. An empty value preserves normal selection. The selected family must be registered; components without registrations in that family keep their normal selection. |
| `enable_graph` | `bool` | `false` | Whether to enable graph execution for the decode phase to reduce kernel-launch overhead and device idle time. Supports CUDA Graph, ACL Graph (NPU), MLU Graph, and DCU Graph. See [Graph Mode](/en/features/graph_mode/). |
| `python_graph_backend` | `string` | `aclgraph` (NPU), `off` (other platforms) | Selects the Python graph backend. On NPU, ACL Graph runs decode with eager prefill. If an existing NPU launch command only sets `--python_graph_backend=aclgraph`, add `--enable_graph=true`. With the switch omitted, execution stays eager. |
| `disable_graph_warmup` | `bool` | `false` | Skip startup graph warmup and online VLM image warmup. Image-capable VLM services without disaggregated PD otherwise finish synthetic image requests before accepting traffic: a square using the model's image size (448 pixels when unspecified), 896×896, 1344×1792 and 1792×1344 (width×height). The model's normal image processor handles resizing; untested shapes can still have first-use costs. |
| `enable_graph_double_buffer` | `bool` | `true` | Whether to enable double-buffered ACL graph persistent params and graph instances for NPU schedule-overlap decode. |
| `enable_graph_mode_decode_no_padding` | `bool` | `false` | Whether decode graph capture uses the actual `num_tokens` instead of a padded shape. |
| `enable_prefill_piecewise_graph` | `bool` | `false` | Whether to enable piecewise CUDA graph for the prefill phase. Attention runs in eager mode while other operations are captured in CUDA graphs. |
| `enable_graph_vmm_pool` | `bool` | `true` | Whether to enable a VMM-backed CUDA graph memory pool for multi-shape graph memory reuse. |
| `max_tokens_for_graph_mode` | `int32` | `2048` | Maximum number of tokens for graph execution. `0` means no limit. |
| `acl_graph_decode_batch_size_limit` | `int32` | `16` | Decode batch size threshold for ACL graph on NPU. When the actual decode batch size exceeds this value, ACL graph decode falls back to eager mode to avoid OOM. |
| `enable_graph_mm_encoder` | `bool` | `false` | Whether to capture the Python Qwen3-VL multimodal encoder (its ViT) as ACL graphs. Requires `enable_graph`. `enable_graph` captures decode steps only, so a request carrying an image still dispatches the encoder from the Host one operator at a time — about 29 ms on one 910B2, independent of the image size. With this flag that dispatch is removed and replay reproduces the eager output bit for bit. `mm_encoder_graph_capture_shapes` bounds how many shapes are captured. The flag applies to the serving command line only: offline inference (the Python `LLM`/`VLM` API) does not carry it to its workers, so the encoder stays eager there. |
| `mm_encoder_graph_capture_shapes` | `int32` | `8` | How many encode shapes the Python Qwen3-VL multimodal encoder may capture as ACL graphs when `enable_graph_mm_encoder` is set. A shape is the grid (`t`/`h`/`w`, in order) of every image in one encode call; it is captured on its first occurrence and replayed for every later encode of the same shape, while shapes beyond this count stay eager, chosen before the encoder runs rather than after a failure. `0` also disables capture. A captured shape costs device memory in proportion to its patch count — on one 910B2, about 30 MB to 40 MB at 256 to 784 patches and about 120 MB at 3136 — but the graph pool is shared across shapes, so later captures cost less than the first ones and a shape captured after a larger one can even return memory. Over an MMBench run that captured 64 shapes, free HBM fell by about 1.1 GB in total, about 17 MB per shape. Capture happens after the KV cache is allocated, so it draws on the memory `max_memory_utilization` leaves over rather than on the cache, whose size is unchanged. Size it to the deployment's shape count: a fixed resolution at low concurrency has few shapes, high concurrency groups several images into one encode, and free-form image sizes saturate any practical value, leaving the rest eager. |
| `enable_shm` | `bool` | `false` | Whether to enable shared memory for model execution. |
| `use_contiguous_input_buffer` | `bool` | `true` | Whether to use a contiguous device input buffer for model execution. |
| `input_shm_size` | `uint64` | `1024` | Input shared-memory size. Default is 1GB. |
| `output_shm_size` | `uint64` | `128` | Output shared-memory size. Default is 128MB. |
| `random_seed` | `int32` | `-1` | Random seed for the random number generator. `-1` means no fixed seed. |
| `enable_dsa_multi_stream` | `bool` | `false` | Local overlap in the Python GLM indexer: K/weights projections run on a side stream and stay fused when query/cache rows match; the main stream joins before updating the index cache. Non-interleaved RoPE additionally overlaps Q projection/RoPE with cache preparation. Main attention preparation finishes before the indexer. Requires a supported model backend and stream-capable device. |
| `enable_attn_dp_weight_sharding` | `bool` | `false` | Shard Python GLM MLA head-dependent attention weights across TP and DP. Requires DP > 1, CP = 1, layerwise split = 1, and attention heads divisible by TP × DP. Attention still executes TP-local heads on each token owner, with three collectives per layer. MoE uses its independent MoE TP/EP groups. |

## KernelConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `npu_kernel_backend` | `string` | `"AUTO"` | NPU kernel backend. Supported values: `AUTO`, `TORCH`. |
| `enable_fused_mc2` | `int32` | `-1` | Fused MC2 mode for NPU. `-1` uses the auto default, `0` disables fused MC2, positive values enable dense matmul-allreduce, `1` uses DispatchFFNCombine for MoE, `2` uses DispatchGmmCombineDecode for MoE. |

## DiTConfig

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `max_requests_per_batch` | `int32` | `1` | Maximum number of requests per batch. |
| `enable_cache_dit` | `bool` | `false` | Enable optional Cache-DiT for Python eager MiniMax-H3 T2VA, MiniMax-H3 Ref2VA on supported 4- or 8-NPU Ascend 910B2 or 4-, 8-, or 16-NPU Ascend A3 layouts, and Wan2.1 / Wan2.2 I2V. Requires resident weights. |
| `cache_dit_config` | `string` | `""` | JSON file containing Cache-DiT parameter overrides. Request fields override these values. |
| `dit_sp_communication_overlap` | `bool` | `true` | Whether to overlap communication and computation for sequence parallelism. |
| `dit_debug_print` | `bool` | `false` | Whether to print debug information for DiT models. |
| `dit_generation_image_area_max` | `int64` | `0` | Maximum allowed image area (`width * height`) for image generation requests. `0` means no limit. |
| `dit_h3_task_type` | `string` | `"fl2va"` | MiniMax-H3 task type: `fl2va` or `ref2va`. |
| `dit_video_max_jobs` | `int32` | `64` | Maximum number of active and retained video jobs per server. |
| `dit_video_inputs_mib` | `int32` | `1024` | Per-server budget for queued uploads and prepared input tensors in MiB. |
| `dit_video_results_mib` | `int32` | `1024` | Per-server memory budget for retained MP4s in MiB. |
| `dit_video_ttl_s` | `int32` | `3600` | Retention of finished video jobs in seconds. |
| `dit_video_encoder_device` | `string` | `""` | Enable MiniMax-H3 `/v1/videos` with `cpu`, a dedicated device such as `npu:4`, or `shared` for DiT workers. Empty disables the endpoint. |
| `dit_video_encoder_parallel` | `string` | `auto` | Shared encoder only. `auto` uses the widest single group compatible with the attention heads and world size. `fold` uses all TP × SP ranks. With groups of `text_encoder_tp_size` ranks, `tp` uses the first group, `replicate` runs the same prompt on every group and `dp` distributes concurrent prompts across groups. |
| `dit_video_encoder_offload` | `string` | `auto` | Shared encoder weights. `auto` considers device memory, task, quantization and sharding. `always` returns weights to CPU after encoding. `never` keeps them resident. |
| `dit_video_conditioning_cache_mib` | `uint64` | `256` | Host cache budget in MiB per encoder. Shared mode caches visual inputs on the host and allows the same budget per worker for embeddings. `0` disables reuse. |
| `dit_online_quantization` | `string` | `"none"` | Online DiT quantization mode. `none` disables online quantization. `w8a8_dynamic` loads the original floating-point checkpoint and applies W8A8 to the attention and FFN projections in the main DiT blocks, with BF16 projection outputs. Available for Python Wan2.1 I2V 14B (FFN down projections stay in BF16) and MiniMax-H3 T2VA (`dit_h3_task_type=fl2va`, text-only requests) on Ascend NPU and Ref2VA (`dit_h3_task_type=ref2va`) on Ascend A3 under the respective parallelism requirements. |
| `dit_minimax_h3_rainfusion_enabled` | `bool` | `false` | Enable Python MiniMax-H3 RainFusion with TileLang. T2VA (`fl2va` without keyframes) uses the existing 4- or 8-rank FL2VA topologies on Ascend A2 or A3. Ref2VA supports TP2/SP2/VAE4, TP2/SP4/VAE8, TP4/SP2/VAE8 and TP8/SP1/VAE8 on 910B2, or TP2/SP8/VAE16 on A3. Eligible 50-step requests use sparse attention at zero-based steps `[8, 36)`. FL2VA keyframes, other step counts and unsupported token geometries use dense attention. |
| `dit_minimax_h3_rainfusion_wide` | `bool` | `false` | Requires `dit_minimax_h3_rainfusion_enabled=true` and `fl2va`. Extend the T2VA sparse window to `[4, 46)`. Both windows approximate dense attention; the wider window may further reduce quality. |
| `dit_minimax_h3_vae_decoder_partition` | `bool` | `false` | Partition the MiniMax-H3 video VAE decoder blocks between TP2 peers on the PyTorch Ref2VA path. Requires A3, TP2/SP8/VAE16, and adjacent VAE ranks within each TP2 pair. |
| `dit_enable_vae_tiling` | `bool` | `false` | Whether to enable VAE tiling. Currently only supported for `qwen-image-edit-plus`. |
| `dit_vae_image_size` | `int64` | `1048576` | Qwen-Image-Edit-Plus VAE image size used to calculate dimensions. |
| `dit_sparse_attention_enabled` | `bool` | `false` | Whether to enable block-wise sparse attention / RainFusion for WAN. |
| `dit_minimax_h3_video_vae_fp16` | `bool` | `false` | Use FP16 autocast for the Python MiniMax-H3 video VAE on NPU. Requires `dit_minimax_h3_vae_decoder_partition=false`. Checkpoint weights and audio VAE precision stay FP32. |
| `dit_sparse_attention_sparsity` | `double` | `0.5` | Target fraction of blocks to drop in `[0.0, 1.0)`. `0.0` selects dense attention. First-frame protection can reduce the actual sparsity in MindIE-SD. |
| `dit_sparse_attention_pool_size` | `int64` | `128` | Pooling window for block-wise masks. Python Wan requires `128`. |
| `dit_sparse_attention_sparse_start_step` | `int64` | `0` | Sparse attention step index to start sparse attention. Steps before this use dense attention. |
| `dit_sparse_attention_version` | `string` | `"rain_fusion"` | Python Wan maps `rain_fusion` to MindIE-SD `rf_v2` and `sparse_attention` to `rf_v3`. Native Wan uses frame pairing with `aclnnRainFusionAttention` and block decomposition with `aclnnBlockSparseAttention`, respectively. |
| `dit_sparse_attention_mask_refresh_steps` | `int64` | `1` | Recompute the block sparse mask every N diffusion steps. Python Wan requires `1`. |

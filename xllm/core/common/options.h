/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <algorithm>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "common/macros.h"
#include "common/types.h"
#include "core/common/constants.h"
#include "core/framework/eplb/eplb_options.h"

namespace xllm {

class EPLBConfig;
struct DecodeGraphWarmupConfig;

class Options {
 public:
  Options() = default;
  ~Options() = default;

  std::string to_string() const;

  void validate() const;
  void validate(std::string_view model_type) const;

  void resolve_prefill_options();

  // Snapshot the startup EPLB configuration before runtime assembly.
  void initialize_eplb_options(const EPLBConfig& startup_config);

  const EplbControllerConfig& eplb_controller_config() const {
    return eplb_controller_config_;
  }

  bool eplb_use_decode_only_load() const { return eplb_use_decode_only_load_; }

  DecodeGraphWarmupConfig decode_graph_warmup_config() const;

  PROPERTY(std::string, model_path);

  PROPERTY(std::string, model_id);

  // Seed supplied to every worker during model initialization.
  PROPERTY(int32_t, random_seed) = -1;

  // Master captures the startup model implementation for validation and
  // runtime. The offline VLM binding uses this field to select the startup
  // implementation.
  PROPERTY(std::string, model_impl);

  bool uses_python_model() const;

  // Select a named extension family for this instance.
  PROPERTY(std::string, extension_impl);

  PROPERTY(std::optional<std::string>, draft_model_path);

  // model backend
  PROPERTY(std::string, backend);

  // max image num per prompt, default 8
  PROPERTY(int32_t, limit_image_per_prompt) = 8;

  // Speech-to-text upload limit in MiB. Must be positive.
  PROPERTY(int32_t, audio_max_upload_file_mb) = 25;

  // Maximum decoded speech duration in seconds; zero disables the limit.
  PROPERTY(int32_t, audio_max_decode_duration_s) = 600;

  // block size, default 128
  PROPERTY(int32_t, block_size) = 128;

  // the maximum cache size in bytes, default is 0 which means cache size is
  // calculated by available memory * max_memory_utilization
  PROPERTY(int64_t, max_cache_size) = 0;

  // maximum memory utilization allowed, default 0.9
  PROPERTY(double, max_memory_utilization) = 0.9;

  PROPERTY(bool, enable_prefix_cache) = true;

  // maximum encoder cache size in MB (0 disables encoder cache)
  PROPERTY(int64_t, max_encoder_cache_size) = 0;

  PROPERTY(bool, enable_return_mm_full_embeddings) = false;

  PROPERTY(bool, enable_return_embedding_modality_tags) = false;

  // maximum processor cache item count (default 256; 0 disables)
  PROPERTY(int64_t, max_processor_cache_items) = 256;

  // active linear-state slots. 0 derives capacity from the KV cache budget.
  PROPERTY(int64_t, max_linear_state_cache_slots) = 0;

  // max tokens num per batch
  PROPERTY(int32_t, max_tokens_per_batch) = 20480;

  // max sequences num per batch
  PROPERTY(int32_t, max_seqs_per_batch) = 256;

  // the max tokens per chunk for request in prefill stage.
  PROPERTY(int32_t, max_tokens_per_chunk_for_prefill) = -1;

  VALIDATED_PROPERTY(int32_t, num_speculative_tokens, [](int32_t value) {
    return std::max(value, int32_t{0});
  }) = 0;

  PROPERTY(std::string, speculative_algorithm) = "MTP";

  PROPERTY(bool, enable_probabilistic_draft) = false;

  PROPERTY(int32_t, speculative_suffix_cache_max_depth) = 64;

  PROPERTY(int32_t, speculative_suffix_max_cached_requests) = -1;

  PROPERTY(bool, enable_mtp_draft_body_tp1) = false;

  // thread num to handle requests
  PROPERTY(size_t, num_request_handling_threads) = 4;

  PROPERTY(int32_t, max_concurrent_requests) = 200;

  PROPERTY(bool, enable_json_object_output) = true;

  // API overrides applied to the startup EPLB configuration on NPU.
  PROPERTY(std::optional<bool>, enable_eplb);

  PROPERTY(std::optional<int32_t>, redundant_experts_num);

  PROPERTY(std::optional<int64_t>, eplb_update_interval);

  PROPERTY(std::optional<double>, eplb_min_peak_load_improvement);

  PROPERTY(std::optional<std::string>, communication_backend);

  PROPERTY(std::optional<std::string>, rank_tablefile);

  PROPERTY(std::optional<int32_t>, expert_parallel_degree);

  PROPERTY(std::string, task_type);

  PROPERTY(bool, enable_mla) = false;

  PROPERTY(std::string, npu_kernel_backend) = "AUTO";

  PROPERTY(bool, enable_chunked_prefill) = true;

  PROPERTY(bool, enable_dp_fair_token_budget) = true;

  PROPERTY(bool, enable_mix_batch) = true;

  PROPERTY(double, prefill_scheduling_memory_usage_threshold) = 0.95;

  PROPERTY(int32_t, chunked_match_frequency) = 2;

  PROPERTY(double, aggressive_coeff) = 1.0;

  PROPERTY(bool, enable_starve_prevent) = true;

  PROPERTY(double, starve_threshold) = 1.0;

  // Flash Communication 1 (FC1) sequence-parallel optimization.
  PROPERTY(bool, enable_flashcomm1) = false;

  PROPERTY(int32_t, flashcomm1_min_prefill_tokens) = 8192;

  PROPERTY(bool, enable_mmrs_fusion) = false;

  PROPERTY(std::string, mmrs_comm_mode) = "aiv";

  PROPERTY(std::optional<std::string>, master_node_addr);

  PROPERTY(int32_t, nnodes) = 1;

  PROPERTY(int32_t, node_rank) = 0;

  PROPERTY(int32_t, dp_size) = 1;

  PROPERTY(int32_t, cp_size) = 1;

  // KV-cache shard width; 0 follows cp_size, 1 disables sharding.
  PROPERTY(int32_t, kv_split_size) = 1;

  // Layer-owner KV cache group size within each attention TP group.
  PROPERTY(int32_t, layerwise_split_size) = 1;

  // Distribute multimodal encoder work within each language-model TP group.
  PROPERTY(bool, enable_mm_encoder_dp) = false;

  [[nodiscard]] int32_t kv_split_size_effective() const noexcept {
    return kv_split_size_ > 0 ? kv_split_size_ : cp_size_;
  }

  PROPERTY(int32_t, ep_size) = 1;

  PROPERTY(int32_t, tp_size) = 1;

  PROPERTY(int32_t, sp_size) = 1;

  PROPERTY(int32_t, cfg_size) = 1;

  PROPERTY(int32_t, vae_size) = 1;

  PROPERTY(int32_t, text_encoder_tp_size) = 1;

  PROPERTY(std::optional<std::string>, instance_name);

  PROPERTY(bool, enable_disagg_pd) = false;

  PROPERTY(bool, enable_schedule_overlap) = true;

  PROPERTY(InstanceRole, instance_role) = InstanceRole::DEFAULT;

  PROPERTY(std::string, kv_cache_transfer_mode) = "PUSH";

  PROPERTY(uint16_t, transfer_listen_port) = 26000;

  PROPERTY(std::optional<std::string>, etcd_addr);

  PROPERTY(std::optional<std::string>, etcd_namespace);

  PROPERTY(bool, enable_service_routing) = false;

  PROPERTY(std::optional<std::string>, tool_call_parser);

  // Missing or empty parser names leave default reasoning disabled.
  PROPERTY(std::optional<std::string>, reasoning_parser);

  PROPERTY(std::string, priority_strategy) = "fcfs";

  PROPERTY(double, host_blocks_factor) = 0.0;
  PROPERTY(bool, enable_fabric_host_kv) = false;
  PROPERTY(bool, enable_fabric_prefill_offload) = true;

  PROPERTY(bool, enable_kvcache_store) = false;

  PROPERTY(std::string, store_backend) = "mooncake";
  PROPERTY(std::string, store_protocol) = "tcp";

  PROPERTY(std::string, store_rdma_devices) = "";

  PROPERTY(uint32_t, max_inflight_lookups) = kDefaultMaxInflightLookups;

  PROPERTY(std::string, store_master_server_address) = "";

  PROPERTY(std::string, store_metadata_server) = "";

  PROPERTY(std::string, store_local_hostname) = "";

  PROPERTY(bool, enable_multi_stream_parallel) = false;

  PROPERTY(bool, enable_profile_step_time) = false;

  PROPERTY(bool, enable_profile_token_budget) = false;

  PROPERTY(bool, enable_latency_aware_schedule) = false;
  // the max prompt length for profile
  PROPERTY(int32_t, profile_max_prompt_length) = 2048;
  // true if generate kv cache for profile
  PROPERTY(bool, enable_profile_kv_blocks) = true;
  // true if disable ttft profiling
  PROPERTY(bool, disable_ttft_profiling) = false;

  // Online timeline profiling control, backend and trace output directory.
  PROPERTY(bool, enable_online_profile) = false;
  PROPERTY(std::string, profile_backend) = "torch";
  PROPERTY(std::string, profile_dir) = "";

  // enable CUDA graph/ACL graph for performance optimization
  PROPERTY(bool, enable_graph) = false;
  // Compile Python model execution with torch.compile.
  PROPERTY(bool, enable_torch_compile) = false;
  // Overlap projections within the Python GLM DSA indexer.
  PROPERTY(bool, enable_dsa_multi_stream) = false;
  // Shard Python GLM MLA attention weights across TP and DP ranks.
  PROPERTY(bool, enable_attn_dp_weight_sharding) = false;
  // skip synthetic graph warmup while retaining lazy graph capture
  PROPERTY(bool, disable_graph_warmup) = false;
  // Use FIA for NPU decode attention.
  PROPERTY(bool, enable_fia_decode) = false;
  // Allocate CUDA graph memory from the VMM pool.
  PROPERTY(bool, enable_graph_vmm_pool) = true;
  // Python vision encoder graph policy; offline executors retain eager
  // encoding.
  PROPERTY(bool, enable_graph_mm_encoder) = false;
  PROPERTY(int32_t, mm_encoder_graph_capture_shapes) = 8;
  // alternate NPU graph slots so input preparation can overlap replay
  PROPERTY(bool, enable_graph_double_buffer) = true;
  // enable graph-mode decode without padding
  PROPERTY(bool, enable_graph_mode_decode_no_padding) = false;
  // enable piecewise graph for prefill
  PROPERTY(bool, enable_prefill_piecewise_graph) = false;
  // maximum number of tokens for graph execution
  PROPERTY(int32_t, max_tokens_for_graph_mode) = 2048;
  // maximum per-DP-rank decode batch size for NPU graphs
  PROPERTY(int32_t, acl_graph_decode_batch_size_limit) = 16;
  // all requests use single global ttft
  PROPERTY(int32_t, max_global_ttft_ms) = std::numeric_limits<int32_t>::max();
  // all requests use single global tpot
  PROPERTY(int32_t, max_global_tpot_ms) = std::numeric_limits<int32_t>::max();

  // dit
  // max requests per batch
  PROPERTY(int, max_requests_per_batch) = 0;

  // for offline inference: start with offline inference, default is false
  PROPERTY(bool, enable_offline_inference) = false;

  // disable per-request statistic logs.
  PROPERTY(bool, disable_log_stats) = false;
  // for offline inference: the path to spawn worker binary
  PROPERTY(std::string, spawn_worker_path) = "";

  // use shared memory for inter-process communication in the single-machine
  // multi-GPU scenario.
  PROPERTY(bool, enable_shm) = false;

  PROPERTY(uint64_t, input_shm_size) = 1024;

  PROPERTY(uint64_t, output_shm_size) = 128;

  // whether the worker and master are on the same machine.
  PROPERTY(bool, is_local) = false;

  // Index ID for internal server ID, which must be set different values
  // if the model supports multiple version or there are multiple models.
  PROPERTY(int64_t, server_idx) = 0;

  // Prefetch timeout for prefetch from kv cache store
  PROPERTY(uint32_t, prefetch_timeout) = 120000;

  // Prefetch from kvcache store copy batch size
  PROPERTY(uint32_t, prefetch_batch_size) = 2;

  // Host KV layer-wise copy batches.
  PROPERTY(uint32_t, layers_wise_copy_batchs) = 4;

  // KV cache data type for quantization.
  // "auto" (default): KV cache dtype aligns with model dtype (no quantization).
  // "int8": Enables INT8 quantization. Only supported on MLU backend.
  PROPERTY(std::string, kv_cache_dtype) = "auto";

  // Indexer keys use the model dtype ("auto") or INT8 with per-token scales.
  PROPERTY(std::string, indexer_cache_dtype) = "auto";

  // Capacity of the scheduler request queue.
  PROPERTY(int32_t, request_queue_size) = 100000;

  PROPERTY(MasterStatus, master_status) = MasterStatus::WAKEUP;

 private:
  EplbControllerConfig eplb_controller_config_;
  bool eplb_use_decode_only_load_ = false;
};

}  // namespace xllm

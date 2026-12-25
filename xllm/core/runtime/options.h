/* Copyright 2025-2026 The xLLM Authors.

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

#include <torch/types.h>

#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/macros.h"
#include "common/types.h"
#include "core/common/constants.h"
#include "core/framework/eplb/eplb_options.h"
#include "core/kv_cache/layout/cache_layout_types.h"

namespace xllm {

class ModelArgs;

struct ParallelArgs;

namespace runtime {

class Options {
 public:
  void validate_startup() const;
  void validate(std::string_view model_type) const;
  void validate(std::string_view model_type,
                const ParallelArgs& parallel_args) const;

  PROPERTY(std::string, model_path);

  PROPERTY(std::string, model_id);

  PROPERTY(int32_t, random_seed) = -1;

  // Supplied by the master or spawn boundary; empty selects the native model.
  PROPERTY(std::string, model_impl);

  PROPERTY(std::string, extension_impl);

  PROPERTY(std::optional<std::string>, draft_model_path);

  // model backend
  PROPERTY(std::string, backend);

  // devices for execute model
  PROPERTY(std::vector<torch::Device>, devices);

  // the number of slots per block, default 128, value must be multiple of 16
  PROPERTY(int32_t, block_size) = 128;

  // 0 means that cache size is calculated by available memory
  PROPERTY(int64_t, max_cache_size) = 0;

  // maximum memory utilization allowed, default 0.9
  PROPERTY(double, max_memory_utilization) = 0.9;

  // enable prefix cache
  PROPERTY(bool, enable_prefix_cache) = true;

  // maximum encoder cache size in MB (0 disables encoder cache)
  PROPERTY(int64_t, max_encoder_cache_size) = 0;
  int64_t encoder_cache_size_bytes(const ModelArgs& args) const;

  PROPERTY(bool, enable_return_mm_full_embeddings) = false;

  PROPERTY(bool, enable_return_embedding_modality_tags) = false;

  // maximum processor cache item count (default 256; 0 disables)
  PROPERTY(int64_t, max_processor_cache_items) = 256;

  // active linear-state slots. 0 derives capacity from the KV cache budget.
  PROPERTY(int64_t, max_linear_state_cache_slots) = 0;

  // the number of speculative tokens per step
  PROPERTY(int32_t, num_speculative_tokens) = 0;

  PROPERTY(std::string, speculative_algorithm) = "mtp";

  PROPERTY(bool, enable_probabilistic_draft) = false;

  PROPERTY(int32_t, speculative_suffix_cache_max_depth) = 64;

  PROPERTY(int32_t, speculative_suffix_max_cached_requests) = -1;

  PROPERTY(bool, enable_mtp_draft_body_tp1) = false;

  PROPERTY(bool, is_draft_engine) = false;

  CacheNamespace cache_namespace() const;
  Options& cache_namespace(CacheNamespace cache_namespace);
  void validate_shared_python_kv_cache(const ModelArgs& args) const;
  bool uses_single_rank_draft() const;

  PROPERTY(EplbControllerConfig, eplb_controller_config);

  PROPERTY(EplbWorkerConfig, eplb_worker_config);

  PROPERTY(int32_t, world_size) = 1;

  // task type, support 'generate' and 'embed' currently
  PROPERTY(std::string, task_type) = "generate";

  PROPERTY(bool, enable_mla) = false;

  PROPERTY(std::string, npu_kernel_backend) = "AUTO";

  // master node address when we launch a multi-node task.
  PROPERTY(std::optional<std::string>, master_node_addr);

  // total nodes num
  PROPERTY(int32_t, nnodes) = 1;

  // the node_rank of current worker process at.
  PROPERTY(int32_t, node_rank) = 0;

  // data parallelism size, currently mainly used for MoE model
  // default set as 1 for non-MoE model
  PROPERTY(int32_t, dp_size) = 1;

  PROPERTY(bool, enable_dp_fair_token_budget) = true;

  // expert parallelism size, currently mainly used for MoE model
  // Default set as 1 for non-MoE model.
  PROPERTY(int32_t, ep_size) = 1;

  // Context parallelism size
  PROPERTY(int32_t, cp_size) = 1;

  // Zero inherits CP width through ParallelArgs::kv_split_size_effective().
  PROPERTY(int32_t, kv_split_size) = 1;

  PROPERTY(int32_t, layerwise_split_size) = 1;

  PROPERTY(bool, enable_mm_encoder_dp) = false;

  // tensor parallelism size
  // Default set as 1
  PROPERTY(int32_t, tp_size) = 1;

  // sequence parallelism size
  // Default set as 1
  PROPERTY(int32_t, sp_size) = 1;

  // classifier-free guidance parallelism size
  // Default set as 1
  PROPERTY(int32_t, cfg_size) = 1;

  // vae patch parallelism size
  // Default set as 1
  PROPERTY(int32_t, vae_size) = 1;

  // text encoder tensor parallelism size
  // Default set as 1
  PROPERTY(int32_t, text_encoder_tp_size) = 1;

  // enable enable_schedule_overlap to improve runtime execution efficiency.
  PROPERTY(bool, enable_schedule_overlap) = true;

  // enable chunked prefill.
  PROPERTY(bool, enable_chunked_prefill) = true;

  PROPERTY(bool, enable_json_object_output) = true;

  // Flash Communication 1 (FC1) sequence-parallel optimization.
  PROPERTY(bool, enable_flashcomm1) = false;

  PROPERTY(int32_t, flashcomm1_min_prefill_tokens) = 8192;

  PROPERTY(bool, enable_mmrs_fusion) = false;

  PROPERTY(std::string, mmrs_comm_mode) = "aiv";

  // enable returning aux_hidden_states in graph executor output.
  PROPERTY(bool, enable_graph_aux_hidden_states) = false;

  // the max sequences limit of a batch.
  PROPERTY(int32_t, max_seqs_per_batch) = 256;

  PROPERTY(int32_t, max_concurrent_requests) = 200;

  // the max tokens per chunk for request in prefill stage.
  PROPERTY(int32_t, max_tokens_per_chunk_for_prefill) = -1;

  // for master service, current instance name(ID).
  PROPERTY(std::optional<std::string>, instance_name);

  // enable disaggregated prefill-decode mode.
  PROPERTY(bool, enable_disagg_pd) = false;

  // instance role, support `DEFAULT`, `PREFILL`, `DECODE`, `MIX`
  PROPERTY(InstanceRole, instance_role) = InstanceRole::DEFAULT;

  // transfer kv mode in disaggregated prefill and decode execution.
  // support `PUSH` and `PULL`
  PROPERTY(std::string, kv_cache_transfer_mode) = "PUSH";

  bool kv_push_enabled() const {
    return enable_disagg_pd() && instance_role().can_serve_prefill() &&
           kv_cache_transfer_mode() == "PUSH";
  }

  bool kv_receive_enabled() const;

  // transfer_listen_port needed in disaggregated prefill and decode execution.
  PROPERTY(uint16_t, transfer_listen_port) = 26000;

  // enable service routing mode.
  PROPERTY(bool, enable_service_routing) = false;

  PROPERTY(std::string, priority_strategy) = "fcfs";

  // host block factor, e.g. host block num = host_blocks_factor * hbm block num
  PROPERTY(double, host_blocks_factor) = 0.0;
  PROPERTY(bool, enable_fabric_host_kv) = false;
  PROPERTY(bool, enable_fabric_prefill_offload) = true;

  // enable kvcache store.
  PROPERTY(bool, enable_kvcache_store) = false;

  // store transfer protocol.
  PROPERTY(std::string, store_backend) = "mooncake";
  PROPERTY(std::string, store_protocol) = "tcp";

  PROPERTY(std::string, store_rdma_devices) = "";

  PROPERTY(uint32_t, max_inflight_lookups) = kDefaultMaxInflightLookups;

  // The address information of the Master (IP:Port for default mode and
  // etcd://IP:Port;IP:Port;...;IP:Port for high availability mode)
  PROPERTY(std::string, store_master_server_address) = "";

  // the address of the metadata service (e.g., etcd/Redis) required for
  // Transfer Engine initialization
  PROPERTY(std::string, store_metadata_server) = "";

  //  the IP:Port of the local machine or an accessible domain name (default
  //  value used if port is not included)
  PROPERTY(std::string, store_local_hostname) = "";

  // Prefetch from kvcache store copy batch size
  PROPERTY(uint32_t, prefetch_batch_size) = 2;

  // Maximum idle time for a Store prefetch stream. Zero disables the timeout.
  PROPERTY(uint32_t, prefetch_timeout) = 120000;

  // Layer wise H2D copy batchs
  PROPERTY(uint32_t, layers_wise_copy_batchs) = 4;

  // dit
  // max requests per batch
  PROPERTY(int, max_requests_per_batch) = 0;

  // start with offline inference, default is false
  PROPERTY(bool, enable_offline_inference) = false;

  // disable per-request statistic logs.
  PROPERTY(bool, disable_log_stats) = false;

  // the path to spawn worker binary
  PROPERTY(std::string, spawn_worker_path) = "";

  // use shared memory for inter-process communication in the single-machine
  // multi-GPU scenario.
  PROPERTY(bool, enable_shm) = false;

  // Input shared memory size
  PROPERTY(uint64_t, input_shm_size) = 1024;

  // Output shared memory size
  PROPERTY(uint64_t, output_shm_size) = 128;

  // whether the worker and master are on the same machine.
  PROPERTY(bool, is_local) = false;

  // Index ID for internal server ID, which must be set different values
  // if the model supports multiple version or there are multiple models.
  PROPERTY(int64_t, server_idx) = 0;

  // Online timeline profiling backend and trace output directory.
  PROPERTY(std::string, profile_backend) = "torch";

  PROPERTY(std::string, profile_dir) = "";

  // enable CUDA graph/ACL graph for performance optimization
  PROPERTY(bool, enable_graph) = false;
  PROPERTY(bool, disable_graph_warmup) = false;

  PROPERTY(bool, enable_torch_compile) = false;
  PROPERTY(bool, enable_dsa_multi_stream) = false;
  PROPERTY(bool, enable_attn_dp_weight_sharding) = false;
  PROPERTY(bool, enable_fia_decode) = false;
  // use VMM-backed memory pools for graph captures across shapes
  PROPERTY(bool, enable_graph_vmm_pool) = true;
  // Python vision encoder graph policy; offline executors retain eager
  // encoding.
  PROPERTY(bool, enable_graph_mm_encoder) = false;
  PROPERTY(int32_t, mm_encoder_graph_capture_shapes) = 8;
  // alternate NPU graph slots so input preparation can overlap replay
  PROPERTY(bool, enable_graph_double_buffer) = true;

  // Whether the worker fills the next decode step's graph input during the
  // current replay. Without schedule overlap there is no thread to fill it on.
  bool prepares_graph_input() const {
    return enable_graph() && enable_graph_double_buffer() &&
           enable_schedule_overlap() &&
           (backend() == "llm" || backend() == "vlm");
  }
  // enable graph-mode decode without padding
  PROPERTY(bool, enable_graph_mode_decode_no_padding) = false;
  // enable piecewise graph for prefill
  PROPERTY(bool, enable_prefill_piecewise_graph) = false;
  // maximum number of tokens for graph execution
  PROPERTY(int32_t, max_tokens_for_graph_mode) = 2048;
  // maximum per-DP-rank decode batch size for NPU graphs
  PROPERTY(int32_t, acl_graph_decode_batch_size_limit) = 16;

  // max tokens per batch
  PROPERTY(int32_t, max_tokens_per_batch) = 4096;

  // KV cache data type for quantization.
  // "auto" (default): KV cache dtype aligns with model dtype (no quantization).
  // "int8": Enables INT8 quantization. Only supported on MLU backend.
  PROPERTY(std::string, kv_cache_dtype) = "auto";

  // Indexer keys use the model dtype ("auto") or int8 with per-token scales.
  PROPERTY(std::string, indexer_cache_dtype) = "auto";
};

}  // namespace runtime
}  // namespace xllm

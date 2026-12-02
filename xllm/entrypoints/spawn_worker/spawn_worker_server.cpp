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

#include "entrypoints/spawn_worker/spawn_worker_server.h"

#if defined(USE_NPU)
#include <acl/acl.h>
#endif
#include <signal.h>
#include <unistd.h>

#include <utility>

#include "core/common/global_flags.h"
#include "core/common/prefill_policy.h"
#include "core/distributed_runtime/worker_server.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
#include "core/platform/numa_utils.h"
#endif
#include "core/runtime/options.h"

namespace xllm {

namespace {
std::string get_backend_from_worker_type(const std::string& worker_type) {
  if (worker_type == "LLM" || worker_type == "ELM") {
    return "llm";
  }
  if (worker_type == "VLM" || worker_type == "EVLM" ||
      worker_type == "MMEVLM") {
    return "vlm";
  }

  if (worker_type == "DIT") {
    return "dit";
  }
  return "";
}
}  // namespace

SpawnWorkerServer::SpawnWorkerServer(
    const std::string& master_node_addr,
    int32_t local_rank,
    int32_t global_rank,
    int32_t world_size,
    int32_t device_idx,
    int32_t block_size,
    const std::string& indexer_cache_dtype,
    int32_t max_tokens_per_batch,
    int32_t max_seqs_per_batch,
    bool enable_shm,
    uint64_t input_shm_size,
    uint64_t output_shm_size,
    bool is_local,
    const std::string& task_type,
    const std::string& worker_type,
    bool enable_speculative_decode,
    int32_t num_speculative_tokens,
    const std::string& speculative_algorithm,
    const std::string& communication_backend,
    const std::string& npu_kernel_backend,
    const std::string& rank_tablefile,
    bool enable_graph,
    bool enable_graph_mode_decode_no_padding,
    bool enable_prefill_piecewise_graph,
    int32_t max_tokens_for_graph_mode,
    int64_t max_encoder_cache_size,
    int32_t dp_size,
    int32_t ep_size,
    int32_t cp_size,
    int32_t kv_split_size,
    int32_t tp_size,
    int32_t sp_size,
    int32_t cfg_size,
    int32_t vae_size,
    int32_t text_encoder_tp_size,
    const InstanceRole& instance_role,
    bool enable_mtp_draft_body_tp1,
    bool enable_probabilistic_draft,
    const std::string& model_impl,
    const std::string& extension_impl,
    EplbWorkerConfig eplb_worker_config,
    spawn_worker_protocol::PrefillConfig prefill_config,
    bool enable_graph_double_buffer,
    int32_t acl_graph_decode_batch_size_limit,
    spawn_worker_protocol::TopologyConfig topology_config,
    bool enable_graph_vmm_pool,
    bool enable_prefix_cache,
    bool enable_fia_decode,
    spawn_worker_protocol::ProfilingOptions profiling_options,
    bool enable_torch_compile) {
  // TODO: pass whole xllm::runtime::Options here from main process.
  xllm::runtime::Options runner_options;
  const std::string backend = get_backend_from_worker_type(worker_type);
  CHECK(!backend.empty()) << "Unsupported worker_type for backend mapping: "
                          << worker_type;
  const bool is_dit_backend = backend == "dit";
  const int32_t effective_sp_size = is_dit_backend ? sp_size : 1;
  const int32_t effective_cfg_size = is_dit_backend ? cfg_size : 1;
  const int32_t effective_text_encoder_tp_size =
      is_dit_backend ? text_encoder_tp_size : 1;
  const PrefillPolicy prefill_policy(
      max_tokens_per_batch,
      prefill_config.max_chunk_tokens,
      prefill_config.enable_chunked_prefill,
      prefill_config.enable_dp_fair_token_budget);
  auto& kv_cache_config = KVCacheConfig::get_instance();
  kv_cache_config.enable_prefix_cache(enable_prefix_cache)
      .block_size(block_size)
      .indexer_cache_dtype(indexer_cache_dtype);
  kv_cache_config.validate();
  runner_options.block_size(kv_cache_config.block_size())
      .indexer_cache_dtype(indexer_cache_dtype)
      .backend(backend)
      .profile_backend(std::move(profiling_options.backend))
      .profile_dir(std::move(profiling_options.directory))
      .model_impl(model_impl)
      .extension_impl(extension_impl)
      .eplb_worker_config(std::move(eplb_worker_config))
      .world_size(world_size)
      .max_tokens_per_batch(max_tokens_per_batch)
      .max_tokens_per_chunk_for_prefill(
          static_cast<int32_t>(prefill_policy.chunk_tokens()))
      .enable_chunked_prefill(prefill_config.enable_chunked_prefill)
      .enable_dp_fair_token_budget(prefill_config.enable_dp_fair_token_budget)
      .max_seqs_per_batch(max_seqs_per_batch)
      .enable_speculative_decode(enable_speculative_decode)
      .enable_mtp_draft_body_tp1(enable_mtp_draft_body_tp1)
      .num_speculative_tokens(num_speculative_tokens)
      .speculative_algorithm(speculative_algorithm)
      .enable_probabilistic_draft(enable_probabilistic_draft)
      .enable_schedule_overlap(/*enable_schedule_overlap=*/false)
      .enable_offline_inference(/*enable_offline_inference=*/true)
      .master_node_addr(master_node_addr)
      .dp_size(dp_size)
      .ep_size(ep_size)
      .cp_size(cp_size)
      .kv_split_size(kv_split_size)
      .layerwise_split_size(topology_config.layerwise_split_size)
      .enable_mm_encoder_dp(topology_config.enable_mm_encoder_dp)
      .tp_size(tp_size)
      .sp_size(effective_sp_size)
      .cfg_size(effective_cfg_size)
      .vae_size(is_dit_backend ? vae_size : 1)
      .text_encoder_tp_size(effective_text_encoder_tp_size)
      .enable_shm(enable_shm)
      .input_shm_size(input_shm_size)
      .output_shm_size(output_shm_size)
      .is_local(is_local)
      .npu_kernel_backend(npu_kernel_backend)
      .enable_graph(enable_graph)
      .enable_torch_compile(enable_torch_compile)
      .enable_fia_decode(enable_fia_decode)
      .enable_graph_vmm_pool(enable_graph_vmm_pool)
      .enable_graph_double_buffer(enable_graph_double_buffer)
      .acl_graph_decode_batch_size_limit(acl_graph_decode_batch_size_limit)
      .enable_graph_mode_decode_no_padding(enable_graph_mode_decode_no_padding)
      .enable_prefill_piecewise_graph(enable_prefill_piecewise_graph)
      .max_tokens_for_graph_mode(max_tokens_for_graph_mode)
      .enable_prefix_cache(enable_prefix_cache)
      .task_type(task_type)
      .instance_role(instance_role)
      .max_encoder_cache_size(max_encoder_cache_size);
  ModelConfig::get_instance().model_impl(model_impl);
  ExecutionConfig::get_instance().extension_impl(extension_impl);
  // Legacy model and layer consumers still read batch limits from this
  // singleton.
  SchedulerConfig::get_instance()
      .max_tokens_per_batch(max_tokens_per_batch)
      .max_seqs_per_batch(max_seqs_per_batch)
      .max_tokens_per_chunk_for_prefill(
          runner_options.max_tokens_per_chunk_for_prefill())
      .enable_dp_fair_token_budget(runner_options.enable_dp_fair_token_budget())
      .enable_schedule_overlap(false);
  ParallelConfig::get_instance()
      .dp_size(dp_size)
      .ep_size(ep_size)
      .cp_size(cp_size)
      .kv_split_size(kv_split_size)
      .layerwise_split_size(topology_config.layerwise_split_size)
      .enable_mm_encoder_dp(topology_config.enable_mm_encoder_dp)
      .tp_size(tp_size)
      .sp_size(effective_sp_size)
      .cfg_size(effective_cfg_size)
      .text_encoder_tp_size(effective_text_encoder_tp_size)
      .communication_backend(communication_backend);
  DistributedConfig::get_instance().master_node_addr(master_node_addr);
  EPLBConfig::get_instance().rank_tablefile(rank_tablefile);

  xllm::Device device{device_idx};
  device.set_device();

#if defined(USE_NPU)
  device.init_device_context();
  KernelConfig::get_instance().npu_kernel_backend(npu_kernel_backend);
#endif
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
  // Bind worker process to the same NUMA node as the device
  // This prevents the process from spanning across NUMA nodes, which would
  // significantly degrade memory access and other performance aspects
  int32_t numa_node = numa::get_device_numa_node(device_idx);
  if (numa_node >= 0) {
    LOG(INFO) << "Worker process (device " << device_idx
              << ") binding to NUMA node " << numa_node;
    int32_t ret = numa::bind_process_to_numa_node(numa_node);
    if (ret != 0) {
      LOG(WARNING) << "Failed to bind worker process to NUMA node " << numa_node
                   << ", continuing without NUMA binding";
    }
  } else {
    LOG(INFO) << "NUMA node detection not available or not needed for device "
              << device_idx;
  }
#endif

  ParallelArgs parallel_args(global_rank,
                             world_size,
                             dp_size,
                             cp_size,
                             /* process_group = */ nullptr,
                             ep_size);
  worker_server_ = std::make_unique<WorkerServer>(local_rank,
                                                  master_node_addr,
                                                  done_,
                                                  parallel_args,
                                                  device,
                                                  runner_options,
                                                  worker_type,
                                                  false);
}

SpawnWorkerServer::~SpawnWorkerServer() = default;

void SpawnWorkerServer::handle_signal(int signum) {
  (void)signum;
  _exit(0);
}

void SpawnWorkerServer::run() {
  signal(SIGINT, SpawnWorkerServer::handle_signal);
  signal(SIGTERM, SpawnWorkerServer::handle_signal);
  signal(SIGHUP, SpawnWorkerServer::handle_signal);

  // Keep process alive until SIGTERM/SIGINT arrives from parent teardown.
  while (true) {
    pause();
  }
}

}  // namespace xllm

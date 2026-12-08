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

#include "core/distributed_runtime/worker_server.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/device.h"
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
#include "core/platform/numa_utils.h"
#endif
#include "core/runtime/options.h"

namespace xllm {

SpawnWorkerServer::SpawnWorkerServer(int32_t local_rank,
                                     int32_t global_rank,
                                     int32_t device_idx,
                                     WorkerType worker_type,
                                     const runtime::Options& options,
                                     const std::string& communication_backend,
                                     const std::string& rank_tablefile) {
  ExecutionConfig::get_instance().extension_impl(options.extension_impl());
  // Legacy model and layer consumers still read batch limits from this
  // singleton.
  SchedulerConfig::get_instance()
      .max_tokens_per_batch(options.max_tokens_per_batch())
      .max_seqs_per_batch(options.max_seqs_per_batch())
      .max_tokens_per_chunk_for_prefill(
          options.max_tokens_per_chunk_for_prefill())
      .enable_dp_fair_token_budget(options.enable_dp_fair_token_budget())
      .enable_schedule_overlap(false);
  ParallelConfig::get_instance()
      .dp_size(options.dp_size())
      .ep_size(options.ep_size())
      .cp_size(options.cp_size())
      .kv_split_size(options.kv_split_size())
      .layerwise_split_size(options.layerwise_split_size())
      .enable_mm_encoder_dp(options.enable_mm_encoder_dp())
      .tp_size(options.tp_size())
      .sp_size(options.sp_size())
      .cfg_size(options.cfg_size())
      .text_encoder_tp_size(options.text_encoder_tp_size())
      .communication_backend(communication_backend);
  DistributedConfig::get_instance().master_node_addr(
      options.master_node_addr().value());
  EPLBConfig::get_instance().rank_tablefile(rank_tablefile);

  xllm::Device device{device_idx};
  device.set_device();

#if defined(USE_NPU)
  device.init_device_context();
  KernelConfig::get_instance().npu_kernel_backend(options.npu_kernel_backend());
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
                             options.world_size(),
                             options.dp_size(),
                             options.cp_size(),
                             /* process_group = */ nullptr,
                             options.ep_size());
  worker_server_ = std::make_unique<WorkerServer>(
      local_rank, done_, parallel_args, device, options, worker_type);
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

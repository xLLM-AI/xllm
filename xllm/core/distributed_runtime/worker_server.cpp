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

#include "worker_server.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <glog/logging.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <torch/torch.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>

#include "core/distributed_runtime/spawn_worker_protocol.h"
#include "core/distributed_runtime/worker_service.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/parallel_state/parallel_topology.h"
#include "core/platform/platform.h"
#include "core/transport/shared_memory_transport.h"
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
#include "core/platform/numa_utils.h"
#endif
#include "core/runtime/options.h"
#include "framework/parallel_state/collective_communicator.h"
#include "framework/parallel_state/dit_collective_communicator.h"
#include "runtime/forward_params.h"
#include "runtime/worker.h"
#include "server/xllm_server_registry.h"
#include "util/net.h"

extern char** environ;

namespace xllm {
namespace {
void handle_signal(int signum) { _exit(0); }

void sync_master_node(const std::string& master_node_addr,
                      const proto::AddressInfo& addr_info) {
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.connection_type = "single";
  options.timeout_ms = 10000;
  options.max_retry = 3;
  CHECK_EQ(channel.Init(
               master_node_addr.c_str(), /*load_balancer_name=*/"", &options),
           0)
      << "Failed to initialize BRPC channel to " << master_node_addr;
  proto::Collective_Stub stub(&channel);
  const auto attempts = ServiceConfig::get_instance().max_reconnect_count();
  for (int32_t attempt = 0; attempt < attempts; ++attempt) {
    if (attempt > 0) {
      std::this_thread::sleep_for(std::chrono::seconds(/*rep=*/3));
    }
    brpc::Controller controller;
    proto::CommUniqueIdList response;
    stub.Sync(&controller, &addr_info, &response, /*done=*/nullptr);
    if (!controller.Failed()) {
      return;
    }
    LOG(WARNING) << "Worker#" << addr_info.global_rank()
                 << " failed to connect to " << master_node_addr << ": "
                 << controller.ErrorText();
  }
  LOG(FATAL) << "Worker#" << addr_info.global_rank()
             << " failed to register with " << master_node_addr;
}

}  // namespace

void WorkerServer::create_server(const runtime::Options& options,
                                 const torch::Device& d,
                                 int32_t global_rank,
                                 WorkerType worker_type) {
  const auto& master_node_addr = options.master_node_addr().value();
  const std::string addr = net::get_route_ip(master_node_addr);
  CHECK(!addr.empty()) << "Failed to select a local address for master "
                       << master_node_addr;
  if (options.enable_offline_inference()) {
    ExecutionConfig::get_instance()
        .enable_graph(options.enable_graph())
        .enable_graph_mode_decode_no_padding(
            options.enable_graph_mode_decode_no_padding())
        .enable_prefill_piecewise_graph(
            options.enable_prefill_piecewise_graph())
        .max_tokens_for_graph_mode(options.max_tokens_for_graph_mode());
  }
#if defined(USE_NPU)
  KernelConfig::get_instance().npu_kernel_backend(options.npu_kernel_backend());
#endif
  Device device(d);
  device.set_device();
  LOG(INFO) << "Create worker server with device: " << device.index();

  std::unique_ptr<SharedMemoryTransport> input_shm;
  std::unique_ptr<SharedMemoryTransport> output_shm;
  if (options.is_local() && options.enable_shm()) {
    const auto group_size = parallel_state::get_workers_per_dp_rank(
        options.world_size(), options.dp_size());
    input_shm = std::make_unique<SharedMemoryTransport>(
        SharedMemoryTransport::input_name(master_node_addr,
                                          global_rank / group_size),
        options.input_shm_size());
    output_shm = std::make_unique<SharedMemoryTransport>(
        SharedMemoryTransport::output_name(master_node_addr, global_rank),
        options.output_shm_size());
  }

#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
  // Bind worker thread to the same NUMA node as the device
  // This prevents the thread from spanning across NUMA nodes, which would
  // significantly degrade memory access and other performance aspects
  int32_t numa_node = numa::get_device_numa_node(device.index());
  if (numa_node >= 0) {
    LOG(INFO) << "Worker thread (device " << device.index()
              << ") binding to NUMA node " << numa_node;
    int32_t ret = numa::bind_thread_to_numa_node(numa_node);
    if (ret != 0) {
      LOG(WARNING) << "Failed to bind worker thread to NUMA node " << numa_node
                   << ", continuing without NUMA binding";
    }
  } else {
    LOG(INFO) << "NUMA node detection not available or not needed for device "
              << device.index();
  }
#endif

  auto worker_service = std::make_shared<WorkerService>(options, device);

  auto worker_server =
      ServerRegistry::get_instance().register_server(server_name_);
  CHECK(worker_server->start(worker_service, addr + ":0"))
      << "Failed to start worker server on " << addr;

  auto worker_server_addr =
      addr + ":" + std::to_string(worker_server->listen_port());
  LOG(INFO) << "Worker " << global_rank
            << ": server address: " << worker_server_addr;

  proto::AddressInfo addr_info;
  addr_info.set_address(worker_server_addr);
  addr_info.set_global_rank(global_rank);
#if defined(USE_NPU)
  if (options.enable_fabric_host_kv()) {
    std::string boot_id;
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    CHECK(std::getline(boot, boot_id) && !boot_id.empty());
    struct stat ipc{};
    PCHECK(stat("/proc/self/ns/ipc", &ipc) == 0);
    addr_info.set_ipc_namespace(boot_id + "/" + std::to_string(ipc.st_ino));
  }
#endif
  sync_master_node(master_node_addr, addr_info);

  std::unique_ptr<CollectiveCommunicatorBase> comm;
  if (worker_type == WorkerType::DIT) {
    comm = std::make_unique<DiTCollectiveCommunicator>(
        global_rank,
        options.world_size(),
        options.dp_size(),
        options.tp_size(),
        options.sp_size(),
        options.cfg_size(),
        options.vae_size(),
        options.text_encoder_tp_size());
  } else {
    comm = std::make_unique<CollectiveCommunicator>(
        global_rank,
        options.world_size(),
        options.dp_size(),
        options.ep_size(),
        options.cp_size(),
        options.eplb_worker_config(),
        CollectiveTopologyOptions{
            .kv_split_size = options.kv_split_size(),
            .layerwise_split_size = options.layerwise_split_size(),
            .enable_mm_encoder_dp = options.enable_mm_encoder_dp(),
            .model_impl = options.model_impl()});
  }

  comm->create_process_groups(master_node_addr, device);
  const auto& worker_parallel_args = *comm->parallel_args();
  const int32_t cp_group_size =
      worker_parallel_args.cp_group_ == nullptr
          ? 1
          : worker_parallel_args.cp_group_->world_size();
  const char* cp_sharding_stage =
      options.cp_size() <= 1
          ? "disabled"
          : (Platform::uses_model_cp_sharding() ? "model" : "worker");
  LOG(INFO) << "Worker CP config: cp_size=" << options.cp_size()
            << ", cp_group_size=" << cp_group_size
            << ", cp_sharding_stage=" << cp_sharding_stage
            << ", instance_role=" << options.instance_role().to_string();

  worker_service->set_worker(std::make_unique<Worker>(
      worker_parallel_args, device, options, worker_type));
  if (input_shm) {
    worker_service->create_polling_shm_thread(std::move(input_shm),
                                              std::move(output_shm));
  }

  ready_.decrement_count();

  worker_server->run();
}

WorkerServer::~WorkerServer() {
  if (spawned_worker_pid_ <= 0) {
    auto& registry = ServerRegistry::get_instance();
    if (auto* server = registry.try_get_server(server_name_)) {
      server->stop();
      registry.unregister_server(server_name_);
    }
    worker_thread_.join();
    return;
  }

  if (kill(spawned_worker_pid_, SIGTERM) != 0 && errno != ESRCH) {
    LOG(WARNING) << "Failed to send SIGTERM to spawn worker pid "
                 << spawned_worker_pid_ << ", errno: " << errno;
  }

  int status = 0;
  pid_t ret = waitpid(spawned_worker_pid_, &status, /*options=*/0);
  if (ret == spawned_worker_pid_) {
    LOG(INFO) << "Spawn worker(pid=" << spawned_worker_pid_
              << ") exited with status: " << status;
  } else if (ret < 0 && errno != ECHILD) {
    LOG(WARNING) << "waitpid failed for spawn worker pid "
                 << spawned_worker_pid_ << ", errno: " << errno;
  }
}

void WorkerServer::create_spawn_server(int32_t global_rank,
                                       const torch::Device& d,
                                       const runtime::Options& options,
                                       WorkerType worker_type) {
  const auto& master_node_addr = options.master_node_addr().value();
  std::string local_rank_str =
      std::to_string(global_rank % options.devices().size());
  std::string global_rank_str = std::to_string(global_rank);
  std::string world_size_str = std::to_string(options.world_size());
  std::string device_idx_str = std::to_string(d.index());
  std::string block_size_str = std::to_string(options.block_size());
  std::string max_tokens_per_batch_str =
      std::to_string(options.max_tokens_per_batch());
  std::string max_seqs_per_batch_str =
      std::to_string(options.max_seqs_per_batch());
  std::string input_shm_size_str = std::to_string(options.input_shm_size());
  std::string output_shm_size_str = std::to_string(options.output_shm_size());
  std::string instance_role_str = options.instance_role().to_string();
  std::string num_speculative_tokens_str =
      std::to_string(options.num_speculative_tokens());
  const std::string graph_decode_batch_size_limit_str =
      std::to_string(options.acl_graph_decode_batch_size_limit());
  std::string max_tokens_for_graph_mode_str =
      std::to_string(options.max_tokens_for_graph_mode());
  const char* communication_backend_ptr =
      ::xllm::ParallelConfig::get_instance().communication_backend().c_str();
  const char* rank_tablefile_ptr =
      ::xllm::EPLBConfig::get_instance().rank_tablefile().c_str();
  std::string max_encoder_cache_size_str =
      std::to_string(options.max_encoder_cache_size());
  std::string dp_size_str = std::to_string(options.dp_size());
  std::string ep_size_str = std::to_string(options.ep_size());
  std::string cp_size_str = std::to_string(options.cp_size());
  std::string kv_split_size_str = std::to_string(options.kv_split_size());
  const std::string layerwise_split_size_str =
      std::to_string(options.layerwise_split_size());
  std::string tp_size_str = std::to_string(options.tp_size());
  std::string sp_size_str = std::to_string(options.sp_size());
  std::string cfg_size_str = std::to_string(options.cfg_size());
  std::string text_encoder_tp_size_str =
      std::to_string(options.text_encoder_tp_size());
  const EplbWorkerConfig& eplb_worker_config = options.eplb_worker_config();
  const std::string redundant_experts_num_str =
      std::to_string(eplb_worker_config.redundant_experts_num);
  const std::string max_prefill_chunk_str =
      std::to_string(options.max_tokens_per_chunk_for_prefill());
  const std::string vae_size_str = std::to_string(
      worker_type == WorkerType::DIT &&
              ModelConfig::is_python_model_impl(options.model_impl())
          ? options.vae_size()
          : 1);
  std::string spawn_worker_bin_path =
      options.spawn_worker_path() + "/spawn_worker";
  LOG(INFO) << "Spawn worker path: " << spawn_worker_bin_path;
  const char* cp_sharding_stage =
      options.cp_size() <= 1
          ? "disabled"
          : (Platform::uses_model_cp_sharding() ? "model" : "worker");
  LOG(INFO) << "Spawn worker CP config: cp_size=" << options.cp_size()
            << ", global_world_size=" << options.world_size()
            << ", global_rank=" << global_rank
            << ", ep_size=" << options.ep_size()
            << ", cp_sharding_stage=" << cp_sharding_stage
            << ", instance_role=" << instance_role_str;
  const char* argv[] = {
      spawn_worker_bin_path.c_str(),
      master_node_addr.c_str(),
      local_rank_str.c_str(),
      global_rank_str.c_str(),
      world_size_str.c_str(),
      device_idx_str.c_str(),
      block_size_str.c_str(),
      max_tokens_per_batch_str.c_str(),
      max_seqs_per_batch_str.c_str(),
      options.enable_shm() ? "1" : "0",
      options.is_local() ? "1" : "0",
      options.task_type().c_str(),
      worker_type.to_string(),
      num_speculative_tokens_str.c_str(),
      options.speculative_algorithm().c_str(),
      input_shm_size_str.c_str(),
      output_shm_size_str.c_str(),
      communication_backend_ptr,
      options.npu_kernel_backend().c_str(),
      rank_tablefile_ptr,
      options.enable_graph() ? "1" : "0",
      options.enable_graph_mode_decode_no_padding() ? "1" : "0",
      options.enable_prefill_piecewise_graph() ? "1" : "0",
      max_tokens_for_graph_mode_str.c_str(),
      max_encoder_cache_size_str.c_str(),
      dp_size_str.c_str(),
      tp_size_str.c_str(),
      sp_size_str.c_str(),
      cfg_size_str.c_str(),
      cp_size_str.c_str(),
      ep_size_str.c_str(),
      instance_role_str.c_str(),
      options.indexer_cache_dtype().c_str(),
      options.enable_mtp_draft_body_tp1() ? "1" : "0",
      text_encoder_tp_size_str.c_str(),
      options.enable_probabilistic_draft() ? "1" : "0",
      kv_split_size_str.c_str(),
      options.model_impl().c_str(),
      options.extension_impl().c_str(),
      eplb_worker_config.enabled ? "1" : "0",
      redundant_experts_num_str.c_str(),
      eplb_worker_config.use_decode_only_load ? "1" : "0",
      max_prefill_chunk_str.c_str(),
      options.enable_chunked_prefill() ? "1" : "0",
      options.enable_dp_fair_token_budget() ? "1" : "0",
      vae_size_str.c_str(),
      options.enable_graph_double_buffer() ? "1" : "0",
      graph_decode_batch_size_limit_str.c_str(),
      layerwise_split_size_str.c_str(),
      options.enable_mm_encoder_dp() ? "1" : "0",
      options.enable_graph_vmm_pool() ? "1" : "0",
      options.enable_prefix_cache() ? "1" : "0",
      options.enable_fia_decode() ? "1" : "0",
      options.profile_backend().c_str(),
      options.profile_dir().c_str(),
      options.enable_torch_compile() ? "1" : "0",
      options.enable_dsa_multi_stream() ? "1" : "0",
      options.enable_attn_dp_weight_sharding() ? "1" : "0",
      nullptr};
  static_assert(std::size(argv) == spawn_worker_protocol::kArgumentCount + 1);
  const int status = posix_spawnp(&spawned_worker_pid_,
                                  argv[0],
                                  /*file_actions=*/nullptr,
                                  /*attrp=*/nullptr,
                                  const_cast<char**>(argv),
                                  environ);
  CHECK_EQ(status, 0) << "posix_spawnp failed: " << strerror(status);
  LOG(INFO) << "Spawn worker success, pid: " << spawned_worker_pid_;
  ready_.decrement_count();
}

WorkerServer::WorkerServer(int32_t global_rank,
                           const torch::Device& d,
                           const runtime::Options& options,
                           WorkerType worker_type,
                           bool use_spawn_worker) {
  if (use_spawn_worker) {
    create_spawn_server(global_rank, d, options, worker_type);
    return;
  }

  server_name_ = "DistributeWorkerServer" +
                 std::to_string(options.server_idx()) + "_" +
                 std::to_string(global_rank);
  signal(SIGINT, handle_signal);
  signal(SIGTERM, handle_signal);
  worker_thread_ = std::thread(
      &WorkerServer::create_server, this, options, d, global_rank, worker_type);
}

}  // namespace xllm

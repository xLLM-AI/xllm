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

#include "core/distributed_runtime/distributed_worker_manager.h"

#include <folly/futures/Future.h>
#include <glog/logging.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <utility>

#include "core/common/health_check_manager.h"
#include "core/distributed_runtime/collective_service.h"
#include "core/distributed_runtime/remote_worker.h"
#include "core/distributed_runtime/worker_server.h"
#include "core/framework/config/service_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/parallel_state/parallel_topology.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "kv_cache.pb.h"
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
#include "core/platform/numa_utils.h"
#endif
#include "core/util/env_var.h"
#include "core/util/net.h"
#include "core/util/threadpool.h"
#include "server/xllm_server_registry.h"

namespace xllm {

void DistributedWorkerManager::warmup_process_group() const {
#if !defined(USE_NPU)
  if (worker_clients_.size() <= 1) {
    return;
  }
  std::vector<folly::SemiFuture<folly::Unit>> futures;
  futures.reserve(worker_clients_.size());
  for (const auto& worker : worker_clients_) {
    futures.emplace_back(worker->warmup_process_group_async());
  }
  const auto timeout = util::get_int_env(
      /*key=*/"XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS", /*defaultValue=*/4);
  folly::collectAll(futures).within(std::chrono::seconds(timeout)).get();
#endif
}

bool DistributedWorkerManager::start_profile() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  LOG(INFO) << "Starting profiler on " << worker_clients_.size()
            << " worker(s).";
  if (!profile_workers(/*is_start=*/true)) {
    // A partially successful broadcast must not leave other workers tracing.
    if (!profile_workers(/*is_start=*/false)) {
      LOG(ERROR) << "Failed to clean up profiling on some workers. "
                    "Retry /stop_profile.";
    }
    return false;
  }
  return true;
}

bool DistributedWorkerManager::stop_profile() {
  std::lock_guard<std::mutex> lock(profile_mutex_);
  LOG(INFO) << "Stopping profiler on " << worker_clients_.size()
            << " worker(s).";
  return profile_workers(/*is_start=*/false);
}

bool DistributedWorkerManager::profile_workers(bool is_start) {
  if (worker_clients_.empty()) {
    LOG(ERROR) << "No worker clients available for profiling.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(is_start ? worker->start_profile_async()
                                  : worker->stop_profile_async());
  }

  auto results = folly::collectAll(futures).get();
  bool success = true;
  for (const auto& result : results) {
    if (result.hasException()) {
      LOG(ERROR) << "Profiling worker RPC failed: "
                 << result.exception().what();
      success = false;
      continue;
    }
    if (!result.value()) {
      LOG(ERROR) << "Profiling failed on a worker (start=" << is_start << ").";
      success = false;
    }
  }

  return success;
}

namespace {

template <typename Start>
bool run_on_workers(const WorkerClientList& workers, Start start) {
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(workers.size());
  for (const auto& worker : workers) {
    futures.emplace_back(start(*worker));
  }
  const auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool DistributedWorkerManager::init_model(const std::string& model_path,
                                          int32_t random_seed,
                                          MasterStatus master_status) const {
  return run_on_workers(worker_clients_, [&](WorkerClient& worker) {
    return worker.init_model_async(model_path, random_seed, master_status);
  });
}

bool DistributedWorkerManager::allocate_kv_cache(const KVCacheShape& shape,
                                                 InstanceRole role) const {
  const auto allocate =
      role == InstanceRole::DEFAULT
          ? &WorkerClient::allocate_kv_cache_async
          : &WorkerClient::allocate_kv_cache_with_transfer_async;
  return run_on_workers(worker_clients_, [&](WorkerClient& worker) {
    return std::invoke(allocate, worker, shape);
  });
}

void DistributedWorkerManager::connect_global_kv_store(
    KVCacheManager& manager,
    const runtime::Options& options) const {
  CHECK(!worker_clients_.empty());
  const size_t workers_per_dp = parallel_state::get_workers_per_dp_rank(
      worker_clients_.size(), options.dp_size());
  std::vector<StoreKeyPrefixes> layouts(options.dp_size());
  for (size_t rank = 0; rank < worker_clients_.size(); ++rank) {
    proto::StoreKeyLayout layout;
    worker_clients_[rank]->get_store_key_layout(&layout);
    auto& prefixes = layouts[rank / workers_per_dp];
    for (const auto& entry : layout.entries()) {
      prefixes[static_cast<BlockType>(entry.block_type())].insert(
          entry.key_prefix());
    }
  }
  KVStoreConnectionConfig config;
  config.localhost_name = make_store_local_hostname(
      options.store_local_hostname(), worker_clients_.size());
  config.metadata_server = options.store_metadata_server();
  config.backend = options.store_backend();
  config.protocol = options.store_protocol();
  if (config.protocol == "rdma")
    config.rdma_devices = options.store_rdma_devices();
  config.master_server_address = options.store_master_server_address();
  manager.configure_store(
      {KVStoreBackend::create_metadata(config, std::move(layouts)),
       options.prefetch_timeout()});
}

DistributedWorkerManager::DistributedWorkerManager(
    const runtime::Options& options)
    : collective_server_name_("CollectiveServer" +
                              std::to_string(options.server_idx())) {
  options.validate_startup();
  const auto& master_node_addr = options.master_node_addr();
  CHECK(master_node_addr && !master_node_addr->empty())
      << "master_node_addr is empty.";
  const auto& devices = options.devices();
  CHECK(!devices.empty()) << "At least one device is required";
  CHECK(!devices.front().is_cpu()) << "CPU device is not supported";
  for (size_t i = 1; i < devices.size(); ++i) {
    CHECK_EQ(devices[i].type(), devices.front().type())
        << "All devices should be the same type";
  }
  CHECK_GE(options.nnodes(), 1) << "At least one node is required";
  CHECK_GE(options.node_rank(), 0) << "Node rank must >= 0.";
  CHECK_LT(options.node_rank(), options.nnodes())
      << "Node rank must be less than the number of nodes.";
  CHECK_GT(options.dp_size(), 0) << "Data parallel size must be positive.";
  const int32_t world_size =
      static_cast<int32_t>(options.devices().size()) * options.nnodes();
  CHECK_EQ(world_size % options.dp_size(), 0)
      << "Global world size must be divisible by dp size.";

  runtime::Options worker_options = options;
  worker_options.world_size(world_size);
  start_worker_servers(worker_options);
  if (options.node_rank() == 0) {
    connect_worker_clients(worker_options);
  }
  for (const auto& server : worker_servers_) {
    server->wait_until_ready();
  }
}

DistributedWorkerManager::~DistributedWorkerManager() {
  std::lock_guard<std::mutex> lock(link_mutex_);
  // Drain connection work while the worker clients and servers are still alive.
  link_threadpool_.reset();
  HealthCheckManager::instance().stop_health_check_thread();

  XllmServer* collective_server =
      ServerRegistry::get_instance().get_server(collective_server_name_);
  if (collective_server != nullptr) {
    collective_server->stop();
    ServerRegistry::get_instance().unregister_server(collective_server_name_);
  }

  for (auto& server : worker_servers_) {
    server.reset();
  }
}

void DistributedWorkerManager::get_cache_info(
    std::vector<uint64_t>& cluster_ids,
    std::vector<std::string>& addrs,
    std::vector<uint16_t>& ports) const {
  cluster_ids.reserve(cluster_ids.size() + worker_clients_.size());
  addrs.reserve(addrs.size() + worker_clients_.size());
  ports.reserve(ports.size() + worker_clients_.size());
  for (const auto& worker : worker_clients_) {
    uint64_t cluster_id = 0;
    std::string addr;
    uint16_t port = 0;
    worker->get_cache_info(cluster_id, addr, port);
    cluster_ids.emplace_back(cluster_id);
    addrs.emplace_back(std::move(addr));
    ports.emplace_back(port);
  }
}

template <typename Operation>
bool DistributedWorkerManager::run_link_tasks(Operation operation) {
  if (worker_clients_.empty()) {
    LOG(ERROR) << "Only the leader node can change worker connections.";
    return false;
  }
  std::lock_guard<std::mutex> lock(link_mutex_);
  if (!link_threadpool_) {
    link_threadpool_ = std::make_unique<ThreadPool>(
        worker_clients_.size(),
        /*cpu_binding=*/false,
        /*pool_name=*/"DistributedWorkerManager.link");
  }

  std::atomic<bool> success{true};
  TaskGroup tasks(static_cast<int32_t>(worker_clients_.size()));
  for (size_t rank = 0; rank < worker_clients_.size(); ++rank) {
    link_threadpool_->schedule(tasks.wrap([&, rank] {
      if (!operation(rank)) {
        LOG(ERROR) << "Connection update failed for worker " << rank;
        success = false;
      }
    }));
  }
  tasks.wait();
  return success;
}

bool DistributedWorkerManager::set_cluster_link(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    bool link) {
  // Each decode worker negotiates all source edges, including replicated KV
  // heads.
  const auto update =
      link ? &WorkerClient::link_cluster : &WorkerClient::unlink_cluster;
  return run_link_tasks([&](size_t rank) {
    return std::invoke(
        update, *worker_clients_[rank], cluster_ids, addrs, ports);
  });
}

bool DistributedWorkerManager::set_p2p_link(
    const std::vector<std::string>& remote_addrs,
    bool link) {
  if (remote_addrs.size() != worker_clients_.size()) {
    LOG(ERROR) << "remote_addrs size " << remote_addrs.size()
               << " != worker_clients_num " << worker_clients_.size();
    return false;
  }
  const auto update =
      link ? &WorkerClient::link_p2p : &WorkerClient::unlink_p2p;
  return run_link_tasks([&](size_t rank) {
    return std::invoke(update, *worker_clients_[rank], remote_addrs[rank]);
  });
}

void DistributedWorkerManager::start_worker_servers(
    const runtime::Options& options) {
  const auto& devices = options.devices();

  // Each node uses the same device count; global ranks are node-major.
  const int32_t each_node_ranks = static_cast<int32_t>(devices.size());
  const int32_t world_size = options.world_size();
  const int32_t base_rank = options.node_rank() * each_node_ranks;
  const int32_t dp_size = options.dp_size();
  const auto& model_backend = options.backend();
  WorkerType worker_type(WorkerType::INVALID);
  if (model_backend == "llm") {
    if (options.task_type() == "generate") {
      worker_type = WorkerType::LLM;
    } else if (options.task_type() == "embed") {
      worker_type = WorkerType::ELM;
    } else {
      LOG(FATAL) << "Unsupported " << options.task_type()
                 << " for llm model backend";
    }
  } else if (model_backend == "vlm") {
    if (options.task_type() == "generate") {
      worker_type = WorkerType::VLM;
    } else if (options.task_type() == "embed") {
      worker_type = WorkerType::EVLM;
    } else if (options.task_type() == "mm_embed") {
      worker_type = WorkerType::MMEVLM;
    } else {
      LOG(FATAL) << "Unsupported " << options.task_type()
                 << " for vlm model backend";
    }
  } else if (model_backend == "dit") {
    worker_type = WorkerType::DIT;
  } else {
    LOG(FATAL) << "Unsupported " << model_backend << " in multi-node.";
  }
  bool needs_spawn = options.enable_offline_inference() && devices.size() > 1;
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
  int32_t engine_node = -1;
  std::vector<uint8_t> isolated;
  isolated.reserve(devices.size());
  for (const auto& device : devices) {
    const int32_t node = numa::get_device_numa_node(device.index());
    if (engine_node < 0 && node >= 0) {
      engine_node = node;
    }
    const bool remote = node >= 0 && node != engine_node;
    LOG(INFO) << "NUMA mapping: local rank " << isolated.size() << ", device "
              << device.index() << " -> NUMA node " << node;
    isolated.emplace_back(remote);
    needs_spawn |= remote;
  }
#endif
  if (needs_spawn && options.num_speculative_tokens() > 0 &&
      SpeculativeConfig::requires_aux_hidden_capture(
          options.speculative_algorithm())) {
    LOG(FATAL) << options.speculative_algorithm()
               << " does not support spawned workers yet. Disable offline "
                  "spawn workers or use --speculative_algorithm=MTP.";
  }
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
  if (engine_node >= 0 && numa::bind_process_to_numa_node(engine_node) != 0) {
    LOG(WARNING) << "Failed to pin engine process to NUMA node " << engine_node
                 << ", fallback to per-worker affinity only";
  }
#endif
  LOG(INFO) << "Multi-node serving world_size = " << world_size
            << ", each_node_ranks = " << each_node_ranks
            << ", current node rank = " << options.node_rank()
            << ", nnodes = " << options.nnodes() << ", dp_size = " << dp_size
            << ", cp_size = " << options.cp_size()
            << ", ep_size = " << options.ep_size() << ", tp_size = "
            << (worker_type == WorkerType::DIT ? options.tp_size()
                                               : world_size / dp_size);
  if (worker_type == WorkerType::DIT) {
    LOG(INFO) << "DiT sp_size = " << options.sp_size()
              << ", cfg_size = " << options.cfg_size()
              << ", vae_size = " << options.vae_size()
              << ", text_encoder_tp_size = " << options.text_encoder_tp_size();
  }
  worker_servers_.reserve(devices.size());
  for (int32_t i = 0; i < each_node_ranks; ++i) {
    bool spawn = options.enable_offline_inference() && i > 0;
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
    spawn = spawn || isolated[i];
#endif
    worker_servers_.emplace_back(std::make_unique<WorkerServer>(
        base_rank + i, devices[i], options, worker_type, spawn));
  }
}

void DistributedWorkerManager::connect_worker_clients(
    const runtime::Options& options) {
  const auto& master_node_addr = options.master_node_addr().value();
  const int32_t world_size = options.world_size();
  collective_service_ = std::make_shared<CollectiveService>(world_size);
  XllmServer* collective_server =
      ServerRegistry::get_instance().register_server(collective_server_name_);
  CHECK(collective_server->start(
      collective_service_, master_node_addr, collective_server_name_))
      << "Failed to start collective server on address: " << master_node_addr;

  const auto worker_addrs_map = collective_service_->wait();
  shares_fabric_host_storage_ =
      world_size > 1 && collective_service_->workers_share_ipc_namespace();
  worker_clients_.reserve(world_size);
  for (int32_t rank = 0; rank < world_size; ++rank) {
    const auto it = worker_addrs_map.find(rank);
    CHECK(it != worker_addrs_map.end())
        << "Not all workers connected to engine server. Missing rank " << rank;
    auto worker = std::make_shared<RemoteWorker>(rank, it->second, options);
    HealthCheckManager::instance().register_health_check(
        rank, [remote_worker = worker.get()] {
          return remote_worker->check_health();
        });
    worker_clients_.emplace_back(std::move(worker));
  }
  HealthCheckManager::instance().start_health_check_thread(
      ServiceConfig::get_instance().health_check_interval_ms());
  LOG(INFO) << "Started cluster health check thread";
}

std::shared_ptr<const WorkerClientList> share_worker_clients(
    const std::shared_ptr<DistributedWorkerManager>& manager) {
  return {manager, &manager->get_worker_clients()};
}

}  // namespace xllm

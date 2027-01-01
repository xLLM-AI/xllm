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

#include <cstdint>
#include <functional>
#include <unordered_set>
#include <utility>

#include "core/common/health_check_manager.h"
#include "core/distributed_runtime/collective_service.h"
#include "core/distributed_runtime/remote_worker.h"
#include "core/distributed_runtime/worker_server.h"
#include "core/framework/config/service_config.h"
#include "core/framework/parallel_state/parallel_args.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/kv_cache/transfer/kv_store_backend.h"
#include "core/platform/platform.h"
#include "core/runtime/forward_params.h"
#include "core/transport/worker_transport.h"
#include "kv_cache.pb.h"
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
#include "core/platform/numa_utils.h"
#endif
#include "core/util/net.h"
#include "core/util/threadpool.h"
#include "server/xllm_server_registry.h"

namespace xllm {

WorkerTransport& DistributedWorkerManager::worker_transport(size_t rank) const {
  auto* remote = dynamic_cast<RemoteWorker*>(worker_clients_.at(rank).get());
  CHECK(remote != nullptr) << "Rank " << rank << " has no remote transport";
  return remote->transport();
}

template <typename Method>
bool DistributedWorkerManager::collective_rpc(
    Method method,
    std::source_location caller) const {
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (const auto& worker : worker_clients_) {
    futures.emplace_back(std::invoke(method, *worker));
  }
  const auto results = folly::collectAll(futures).get();
  bool success = true;
  for (size_t rank = 0; rank < results.size(); ++rank) {
    const auto& result = results[rank];
    const bool threw = result.hasException();
    if (threw || !result.value()) {
      LOG(ERROR) << caller.function_name() << " failed on worker " << rank
                 << ": "
                 << (threw ? result.exception().what() : "returned false");
      success = false;
    }
  }
  return success;
}

bool DistributedWorkerManager::init_model(const runtime::Options& options,
                                          MasterStatus master_status) const {
  return collective_rpc([&](WorkerClient& worker) {
    return worker.init_model_async(
        options.model_path(), options.random_seed(), master_status);
  });
}

bool DistributedWorkerManager::start_profile() const {
  if (collective_rpc(&WorkerClient::start_profile_async)) {
    return true;
  }
  stop_profile();
  return false;
}

bool DistributedWorkerManager::stop_profile() const {
  return collective_rpc(&WorkerClient::stop_profile_async);
}

bool DistributedWorkerManager::allocate_kv_cache(
    const KVCacheAllocation& allocation,
    InstanceRole instance_role) const {
  const auto allocate =
      instance_role == InstanceRole::DEFAULT
          ? &WorkerClient::allocate_kv_cache_async
          : &WorkerClient::allocate_kv_cache_with_transfer_async;
  return collective_rpc([&](WorkerClient& worker) {
    return std::invoke(allocate, worker, allocation);
  });
}

void DistributedWorkerManager::connect_global_kv_store(
    KVCacheManager& manager,
    const runtime::Options& options) const {
  const size_t workers_per_dp = num_workers() / dp_size_;
  StoreKeyRegistry registry(dp_size_);
  for (size_t rank = 0; rank < worker_clients_.size(); ++rank) {
    proto::StoreKeyLayout layout;
    worker_clients_[rank]->get_store_key_layout(&layout);
    CHECK(registry.register_worker(rank / workers_per_dp, layout))
        << "Incompatible KV Store snapshot layout from worker " << rank;
  }
  KVStoreConnectionConfig config;
  config.localhost_name = make_store_local_hostname(
      options.store_local_hostname(), worker_clients_.size());
  config.metadata_server = options.store_metadata_server();
  config.backend = options.store_backend();
  config.protocol = options.store_protocol();
  if (config.protocol == "rdma") {
    config.rdma_devices = options.store_rdma_devices();
  }
  config.timeout_ms = options.prefetch_timeout();
  config.max_inflight_lookups = options.max_inflight_lookups();
  config.master_server_address = options.store_master_server_address();
  manager.configure_store({KVStoreBackend::create_metadata(
                               config, std::move(registry).take_layouts()),
                           options.prefetch_timeout()});
}

DistributedWorkerManager::DistributedWorkerManager(
    const runtime::Options& options,
    WorkerEndpointFactory factory,
    std::shared_ptr<google::protobuf::Service> additional_collective)
    : DistributedWorkerManager({}, options.dp_size(), options.cp_size()) {
  options.validate_startup();
  CHECK(options.master_node_addr() && !options.master_node_addr()->empty())
      << "master_node_addr is empty.";
  CHECK(!options.devices().empty()) << "At least one device is required";
  for (const auto& device : options.devices()) {
    CHECK_EQ(device.type(), Platform::type_torch())
        << "Invalid accelerator type";
  }
  CHECK_GE(options.node_rank(), 0) << "Node rank must >= 0.";
  CHECK_LT(options.node_rank(), options.nnodes())
      << "Node rank must be less than the number of nodes.";

  if (!factory) {
    const auto& task = options.task_type();
    CHECK(task == "generate" || task == "embed" ||
          (task == "mm_embed" && options.multimodal()))
        << "Unsupported task " << task
        << " for multimodal=" << options.multimodal();
  }
  start_worker_servers(options, factory);
  if (options.node_rank() == 0) {
    connect_worker_clients(options, std::move(additional_collective));
  }
  for (const auto& ready : worker_ready_) {
    ready.wait(false, std::memory_order_acquire);
  }
}

DistributedWorkerManager::DistributedWorkerManager(
    std::vector<std::shared_ptr<WorkerClient>> worker_clients,
    int32_t dp_size,
    int32_t cp_size)
    : dp_size_(dp_size),
      cp_size_(cp_size),
      worker_clients_(std::move(worker_clients)) {
  CHECK(dp_size_ > 0 && cp_size_ > 0 &&
        num_workers() % (static_cast<int64_t>(dp_size_) * cp_size_) == 0);
}

DistributedWorkerManager::~DistributedWorkerManager() {
  std::lock_guard<std::mutex> lock(link_mutex_);
  // Drain connection work while the worker clients and servers are still alive.
  link_threadpool_.reset();
  if (collective_server_name_.empty()) {
    return;
  }
  HealthCheckManager::instance().unregister_health_checks(
      collective_server_name_);

  XllmServer* collective_server =
      ServerRegistry::get_instance().get_server(collective_server_name_);
  if (collective_server != nullptr) {
    collective_server->stop();
    ServerRegistry::get_instance().unregister_server(collective_server_name_);
  }
}

std::span<const std::shared_ptr<WorkerClient>>
DistributedWorkerManager::get_dp_workers(uint32_t dp_rank) const {
  CHECK(!worker_clients_.empty() && dp_rank < static_cast<uint32_t>(dp_size_));
  const size_t count = num_workers() / dp_size_;
  return std::span(worker_clients_).subspan(dp_rank * count, count);
}

void DistributedWorkerManager::get_cache_info(
    std::vector<uint64_t>& cluster_ids,
    std::vector<std::string>& addrs,
    std::vector<uint16_t>& ports) const {
  cluster_ids.reserve(cluster_ids.size() + worker_clients_.size());
  addrs.reserve(addrs.size() + worker_clients_.size());
  ports.reserve(ports.size() + worker_clients_.size());
  for (const auto& worker : worker_clients_) {
    worker->get_cache_info(
        cluster_ids.emplace_back(), addrs.emplace_back(), ports.emplace_back());
  }
}

bool DistributedWorkerManager::apply_link_operation(
    folly::FunctionRef<bool(size_t)> task,
    std::source_location caller) {
  std::lock_guard<std::mutex> lock(link_mutex_);
  if (worker_clients_.empty()) {
    LOG(ERROR) << "Only the leader node can update worker links.";
    return false;
  }
  if (!link_threadpool_) {
    link_threadpool_ = std::make_unique<ThreadPool>(
        num_workers(), false, "DistributedWorkerManager.link");
  }
  std::atomic<bool> success{true};
  TaskGroup group(static_cast<int32_t>(num_workers()));
  for (size_t worker_rank = 0; worker_rank < num_workers(); ++worker_rank) {
    link_threadpool_->schedule(group.wrap([&, worker_rank] {
      if (!task(worker_rank)) {
        LOG(ERROR) << caller.function_name() << " failed on worker "
                   << worker_rank;
        success.store(false, std::memory_order_relaxed);
      }
    }));
  }
  group.wait();
  return success.load(std::memory_order_relaxed);
}

bool DistributedWorkerManager::link_cluster(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports) {
  return apply_link_operation([&](size_t rank) {
    return worker_clients_[rank]->link_cluster(cluster_ids, addrs, ports);
  });
}

bool DistributedWorkerManager::unlink_cluster(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports) {
  return apply_link_operation([&](size_t rank) {
    return worker_clients_[rank]->unlink_cluster(cluster_ids, addrs, ports);
  });
}

bool DistributedWorkerManager::link_p2p(
    const std::vector<std::string>& remote_addrs) {
  if (remote_addrs.size() != worker_clients_.size()) {
    LOG(ERROR) << "remote_addrs size " << remote_addrs.size()
               << " != worker_clients_num " << worker_clients_.size();
    return false;
  }
  return apply_link_operation([&](size_t rank) {
    return worker_clients_[rank]->link_p2p(remote_addrs[rank]);
  });
}

bool DistributedWorkerManager::unlink_p2p(
    const std::vector<std::string>& remote_addrs) {
  if (remote_addrs.size() != worker_clients_.size()) {
    LOG(ERROR) << "remote_addrs size " << remote_addrs.size()
               << " != worker_clients_num " << worker_clients_.size();
    return false;
  }
  return apply_link_operation([&](size_t rank) {
    return worker_clients_[rank]->unlink_p2p(remote_addrs[rank]);
  });
}

namespace {
#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
void setup_numa_affinity_and_isolation(
    const runtime::Options& options,
    std::vector<int32_t>& device_numa_nodes,
    std::vector<bool>& force_spawn_for_numa_isolation) {
  const auto& devices = options.devices();

  device_numa_nodes.assign(devices.size(), -1);
  force_spawn_for_numa_isolation.assign(devices.size(), false);

  std::unordered_set<int32_t> unique_numa_nodes;
  for (size_t i = 0; i < devices.size(); ++i) {
    device_numa_nodes[i] = numa::get_device_numa_node(devices[i].index());
    if (device_numa_nodes[i] >= 0) {
      unique_numa_nodes.insert(device_numa_nodes[i]);
    }

    LOG(INFO) << "NUMA mapping: local rank " << i << ", device "
              << devices[i].index() << " -> NUMA node " << device_numa_nodes[i];
  }

  int32_t engine_numa_node = -1;
  for (const int32_t numa_node : device_numa_nodes) {
    if (numa_node >= 0) {
      engine_numa_node = numa_node;
      break;
    }
  }

  if (engine_numa_node >= 0) {
    if (numa::bind_process_to_numa_node(engine_numa_node) != 0) {
      LOG(WARNING) << "Failed to pin engine process to NUMA node "
                   << engine_numa_node
                   << ", fallback to per-worker affinity only";
    }

    if (unique_numa_nodes.size() > 1) {
      for (size_t i = 0; i < devices.size(); ++i) {
        force_spawn_for_numa_isolation[i] =
            (device_numa_nodes[i] >= 0 &&
             device_numa_nodes[i] != engine_numa_node);
      }
      LOG(INFO) << "Detected multi-NUMA local devices. Workers outside NUMA "
                << engine_numa_node
                << " will be spawned as isolated processes to avoid engine "
                   "process cross-NUMA spanning";
    }
  }
}
#endif

}  // namespace

void DistributedWorkerManager::start_worker_servers(
    const runtime::Options& options,
    const WorkerEndpointFactory& factory) {
  const auto& devices = options.devices();
  const int64_t world_size =
      static_cast<int64_t>(devices.size()) * options.nnodes();
  CHECK(std::in_range<int32_t>(world_size) &&
        world_size % (static_cast<int64_t>(dp_size_) * cp_size_) == 0)
      << "Invalid worker topology";

#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
  std::vector<int32_t> device_numa_nodes;
  std::vector<bool> force_spawn_for_numa_isolation;
  setup_numa_affinity_and_isolation(
      options, device_numa_nodes, force_spawn_for_numa_isolation);
#endif

  const int32_t each_node_ranks = static_cast<int32_t>(devices.size());
  const int32_t base_rank = options.node_rank() * each_node_ranks;
  LOG(INFO) << "Multi-node serving world_size = " << world_size
            << ", each_node_ranks = " << each_node_ranks
            << ", current node rank = " << options.node_rank()
            << ", nnodes = " << options.nnodes() << ", dp_size = " << dp_size_
            << ", cp_size = " << cp_size_ << ", ep_size = " << options.ep_size()
            << ", tp_size = " << world_size / dp_size_ / cp_size_;

  runtime::Options worker_server_options = options;
  worker_server_options.world_size(world_size);
  // Launch every local server before waiting for cluster registration.
  worker_ready_ = std::vector<std::atomic<bool>>(devices.size());
  worker_servers_.reserve(devices.size());
  for (int32_t i = 0; i < each_node_ranks; ++i) {
    const int32_t rank = i + base_rank;

#if defined(USE_CUDA) || defined(USE_MLU) || defined(USE_DCU)
    const bool use_spawn_worker =
        (options.enable_offline_inference() && i > 0) ||
        force_spawn_for_numa_isolation[i];
    if (force_spawn_for_numa_isolation[i]) {
      LOG(INFO) << "Force spawn worker for local rank " << i << " (device "
                << devices[i].index() << ", NUMA " << device_numa_nodes[i]
                << ") to keep each process within a single NUMA region";
    }
#else
    const bool use_spawn_worker = options.enable_offline_inference() && i > 0;
#endif
    ParallelArgs parallel_args(
        rank, world_size, dp_size_, cp_size_, nullptr, options.ep_size());

    worker_servers_.emplace_back(
        std::make_unique<WorkerServer>(i,
                                       worker_ready_[i],
                                       parallel_args,
                                       devices[i],
                                       worker_server_options,
                                       use_spawn_worker,
                                       factory));
  }
}

void DistributedWorkerManager::connect_worker_clients(
    const runtime::Options& options,
    std::shared_ptr<google::protobuf::Service> additional_collective) {
  const auto& devices = options.devices();
  const int32_t each_node_ranks = static_cast<int32_t>(devices.size());
  const int32_t world_size = each_node_ranks * options.nnodes();
  const int32_t dp_local_tp_size = world_size / options.dp_size();
  const auto& master_node_addr = *options.master_node_addr();
  collective_server_name_ =
      "CollectiveServer" + std::to_string(options.server_idx());
  auto collective_service = std::make_shared<CollectiveService>(world_size);
  XllmServer* collective_server =
      ServerRegistry::get_instance().register_server(collective_server_name_);
  CHECK(collective_server->start(collective_service,
                                 master_node_addr,
                                 collective_server_name_,
                                 std::move(additional_collective)))
      << "Failed to start collective server on address: " << master_node_addr;

  const auto worker_addrs_map = collective_service->wait();
  shares_fabric_host_storage_ =
      world_size > 1 && collective_service->workers_share_ipc_namespace();
  worker_clients_.reserve(world_size);
  HealthCheckManager::HealthChecks health_checks;
  health_checks.reserve(world_size);
  for (int32_t rank = 0; rank < world_size; ++rank) {
    const auto it = worker_addrs_map.find(rank);
    CHECK(it != worker_addrs_map.end())
        << "Not all workers connected to engine server. Missing rank " << rank;
    // TODO(CP): support shared memory with CP.
    auto transport = std::make_unique<WorkerTransport>(
        it->second, rank, dp_local_tp_size, options);
    auto worker =
        std::make_shared<RemoteWorker>(rank,
                                       it->second,
                                       devices[rank % each_node_ranks],
                                       std::move(transport));
    health_checks.emplace_back(
        [remote = std::weak_ptr<RemoteWorker>(worker)]() {
          const auto active_worker = remote.lock();
          return !active_worker || active_worker->check_health();
        });
    worker_clients_.push_back(std::move(worker));
  }
  HealthCheckManager::instance().register_health_checks(
      collective_server_name_,
      std::move(health_checks),
      ServiceConfig::get_instance().health_check_interval_ms());
  LOG(INFO) << "Registered worker health checks for "
            << collective_server_name_;
}

}  // namespace xllm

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
#include "core/util/net.h"
#include "core/util/threadpool.h"
#include "server/xllm_server_registry.h"

namespace xllm {

bool DistributedWorkerManager::init_model(const std::string& model_path,
                                          int32_t random_seed,
                                          MasterStatus master_status) const {
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (const auto& worker : worker_clients_) {
    futures.push_back(
        worker->init_model_async(model_path, random_seed, master_status));
  }
  const auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      return false;
    }
  }
  return true;
}

void DistributedWorkerManager::connect_global_kv_store(
    KVCacheManager& manager,
    const runtime::Options& options) const {
  CHECK(!worker_clients_.empty() &&
        worker_clients_.size() % options.dp_size() == 0);
  const size_t workers_per_dp = worker_clients_.size() / options.dp_size();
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
  if (config.protocol == "rdma") {
    config.rdma_devices = options.store_rdma_devices();
  }
  config.timeout_ms = options.prefetch_timeout();
  config.max_inflight_lookups = options.max_inflight_lookups();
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
  const int32_t world_size =
      static_cast<int32_t>(devices.size()) * options.nnodes();

  runtime::Options worker_options = options;
  worker_options.world_size(world_size);
  start_worker_servers(worker_options);
  if (options.node_rank() == 0) {
    connect_worker_clients(worker_options);
  }
  for (const auto& server : worker_servers_) {
    server->wait_until_ready();
  }
  runtime_resources_started_ = true;
}

DistributedWorkerManager::DistributedWorkerManager(
    std::vector<std::shared_ptr<WorkerClient>> worker_clients)
    : worker_clients_(std::move(worker_clients)) {}

DistributedWorkerManager::~DistributedWorkerManager() {
  std::lock_guard<std::mutex> lock(link_mutex_);
  // Drain connection work while the worker clients and servers are still alive.
  link_threadpool_.reset();
  if (!runtime_resources_started_) {
    return;
  }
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

void DistributedWorkerManager::ensure_link_threadpool() {
  if (link_threadpool_ != nullptr) {
    return;
  }
  link_threadpool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/worker_clients_.size(),
      /*cpu_binding=*/false,
      /*pool_name=*/"DistributedWorkerManager.link");
}

bool DistributedWorkerManager::link_cluster(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    int32_t src_dp_size,
    int32_t src_kv_split_size) {
  std::lock_guard<std::mutex> lock(link_mutex_);
  if (worker_clients_.empty()) {
    LOG(ERROR) << "Only the leader node can link clusters.";
    return false;
  }
  const int32_t src_world_size = static_cast<int32_t>(cluster_ids.size());
  if (src_dp_size <= 0 || src_kv_split_size <= 0 || src_world_size <= 0 ||
      src_world_size % src_dp_size != 0 ||
      (src_world_size / src_dp_size) % src_kv_split_size != 0 ||
      addrs.size() != cluster_ids.size() ||
      ports.size() != cluster_ids.size()) {
    LOG(ERROR) << "Invalid source topology for cache layout negotiation.";
    return false;
  }
  ensure_link_threadpool();

  // Every D worker negotiates with all P workers. Logical shard intersection
  // determines which edges carry bytes; modulo TP routing cannot represent
  // non-integer TP changes or KV-head replication.
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (size_t worker_rank = 0; worker_rank < worker_clients_.size();
       ++worker_rank) {
    folly::Promise<bool> promise;
    auto future = promise.getSemiFuture();
    link_threadpool_->schedule([this,
                                promise = std::move(promise),
                                worker_rank,
                                &cluster_ids,
                                &addrs,
                                &ports]() mutable {
      promise.setValue(worker_clients_[worker_rank]->link_cluster(
          cluster_ids, addrs, ports));
    });
    futures.emplace_back(std::move(future));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Link cluster failed.";
      return false;
    }
  }
  return true;
}

bool DistributedWorkerManager::unlink_cluster(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& addrs,
    const std::vector<uint16_t>& ports,
    int32_t src_dp_size,
    int32_t src_kv_split_size) {
  std::lock_guard<std::mutex> lock(link_mutex_);
  if (worker_clients_.empty()) {
    LOG(ERROR) << "Only the leader node can unlink clusters.";
    return false;
  }
  const int32_t src_world_size = static_cast<int32_t>(cluster_ids.size());
  if (src_dp_size <= 0 || src_kv_split_size <= 0 || src_world_size <= 0 ||
      src_world_size % src_dp_size != 0 ||
      (src_world_size / src_dp_size) % src_kv_split_size != 0 ||
      addrs.size() != cluster_ids.size() ||
      ports.size() != cluster_ids.size()) {
    LOG(ERROR) << "Invalid source topology for cache unlink.";
    return false;
  }
  ensure_link_threadpool();

  // Symmetric to link_cluster: close every negotiated source edge.
  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (size_t worker_rank = 0; worker_rank < worker_clients_.size();
       ++worker_rank) {
    folly::Promise<bool> promise;
    auto future = promise.getSemiFuture();
    link_threadpool_->schedule([this,
                                promise = std::move(promise),
                                worker_rank,
                                &cluster_ids,
                                &addrs,
                                &ports]() mutable {
      promise.setValue(worker_clients_[worker_rank]->unlink_cluster(
          cluster_ids, addrs, ports));
    });
    futures.emplace_back(std::move(future));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Unlink cluster failed.";
      return false;
    }
  }
  return true;
}

bool DistributedWorkerManager::link_p2p(
    const std::vector<std::string>& remote_addrs) {
  std::lock_guard<std::mutex> lock(link_mutex_);
  if (worker_clients_.empty()) {
    LOG(ERROR) << "Only the leader node can link P2P addresses.";
    return false;
  }
  if (remote_addrs.size() != worker_clients_.size()) {
    LOG(ERROR) << "remote_addrs size " << remote_addrs.size()
               << " != worker_clients_num " << worker_clients_.size();
    return false;
  }
  ensure_link_threadpool();

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (size_t worker_rank = 0; worker_rank < worker_clients_.size();
       ++worker_rank) {
    folly::Promise<bool> promise;
    auto future = promise.getSemiFuture();
    link_threadpool_->schedule([this,
                                promise = std::move(promise),
                                worker_rank,
                                &remote_addrs]() mutable {
      promise.setValue(
          worker_clients_[worker_rank]->link_p2p(remote_addrs[worker_rank]));
    });
    futures.emplace_back(std::move(future));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Link P2P failed.";
      return false;
    }
  }
  return true;
}

bool DistributedWorkerManager::unlink_p2p(
    const std::vector<std::string>& remote_addrs) {
  std::lock_guard<std::mutex> lock(link_mutex_);
  if (worker_clients_.empty()) {
    LOG(ERROR) << "Only the leader node can unlink P2P addresses.";
    return false;
  }
  if (remote_addrs.size() != worker_clients_.size()) {
    LOG(ERROR) << "remote_addrs size " << remote_addrs.size()
               << " != worker_clients_num " << worker_clients_.size();
    return false;
  }
  ensure_link_threadpool();

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (size_t worker_rank = 0; worker_rank < worker_clients_.size();
       ++worker_rank) {
    folly::Promise<bool> promise;
    auto future = promise.getSemiFuture();
    link_threadpool_->schedule([this,
                                promise = std::move(promise),
                                worker_rank,
                                &remote_addrs]() mutable {
      promise.setValue(
          worker_clients_[worker_rank]->unlink_p2p(remote_addrs[worker_rank]));
    });
    futures.emplace_back(std::move(future));
  }

  auto results = folly::collectAll(futures).get();
  for (const auto& result : results) {
    if (!result.value()) {
      LOG(ERROR) << "Unlink P2P failed.";
      return false;
    }
  }
  return true;
}

void DistributedWorkerManager::start_worker_servers(
    const runtime::Options& options) {
  const auto& devices = options.devices();

  // Each node uses the same device count; global ranks are node-major.
  const int32_t each_node_ranks = static_cast<int32_t>(devices.size());
  const int32_t world_size = options.world_size();
  const int32_t base_rank = options.node_rank() * each_node_ranks;
  const int32_t dp_size = options.dp_size();
  const auto workers_per_dp =
      parallel_state::get_workers_per_dp_rank(world_size, dp_size);
  const bool is_dit = options.backend() == "dit";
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
            << ", ep_size = " << options.ep_size()
            << ", tp_size = " << (is_dit ? options.tp_size() : workers_per_dp);
  if (is_dit) {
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
    worker_servers_.emplace_back(
        std::make_unique<WorkerServer>(base_rank + i, options, spawn));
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

}  // namespace xllm

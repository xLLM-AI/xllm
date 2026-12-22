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

#include <folly/Function.h>
#include <google/protobuf/service.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <string>
#include <vector>

#include "core/common/macros.h"
#include "core/common/types.h"
#include "core/distributed_runtime/worker_endpoint.h"
#include "core/runtime/options.h"

namespace xllm {

class KVCacheManager;
class KVCacheAllocation;
class WorkerServer;
class WorkerClient;
class WorkerTransport;
class ThreadPool;

class DistributedWorkerManager final {
 public:
  explicit DistributedWorkerManager(const runtime::Options& options,
                                    WorkerEndpointFactory factory = {},
                                    std::shared_ptr<google::protobuf::Service>
                                        additional_collective = nullptr);
  explicit DistributedWorkerManager(
      std::vector<std::shared_ptr<WorkerClient>> worker_clients,
      int32_t dp_size = 1,
      int32_t cp_size = 1);
  ~DistributedWorkerManager();

  // Only the leader node creates clients for all global ranks.
  const std::vector<std::shared_ptr<WorkerClient>>& get_worker_clients() const {
    return worker_clients_;
  }

  std::span<const std::shared_ptr<WorkerClient>> get_dp_workers(
      uint32_t dp_rank) const;
  size_t num_workers() const { return worker_clients_.size(); }
  int32_t dp_size() const { return dp_size_; }
  int32_t tp_size() const { return num_workers() / dp_size_ / cp_size_; }

  // External backends reuse the connection and buffers of the rank's client.
  WorkerTransport& worker_transport(size_t rank) const;

  bool init_model(const runtime::Options& options,
                  MasterStatus master_status) const;

  void connect_global_kv_store(KVCacheManager& manager,
                               const runtime::Options& options) const;

  bool shares_fabric_host_storage() const {
    return shares_fabric_host_storage_;
  }

  bool start_profile() const;
  bool stop_profile() const;
  bool allocate_kv_cache(const KVCacheAllocation& allocation,
                         InstanceRole instance_role) const;

  // Appends the transport endpoints in global worker rank order.
  void get_cache_info(std::vector<uint64_t>& cluster_ids,
                      std::vector<std::string>& addrs,
                      std::vector<uint16_t>& ports) const;

  bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& ports);
  bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                      const std::vector<std::string>& addrs,
                      const std::vector<uint16_t>& ports);

  // Each worker links to the remote weight-transfer address at its global rank.
  bool link_p2p(const std::vector<std::string>& remote_addrs);
  bool unlink_p2p(const std::vector<std::string>& remote_addrs);

 private:
  DISALLOW_COPY_AND_ASSIGN(DistributedWorkerManager);

  template <typename Method>
  bool collective_rpc(
      Method method,
      std::source_location caller = std::source_location::current()) const;

  bool apply_link_operation(
      folly::FunctionRef<bool(size_t)> task,
      std::source_location caller = std::source_location::current());
  void start_worker_servers(const runtime::Options& options,
                            const WorkerEndpointFactory& factory);
  void connect_worker_clients(
      const runtime::Options& options,
      std::shared_ptr<google::protobuf::Service> additional_collective);

  std::string collective_server_name_;
  const int32_t dp_size_;
  const int32_t cp_size_;
  std::vector<std::shared_ptr<WorkerClient>> worker_clients_;
  std::mutex link_mutex_;
  std::unique_ptr<ThreadPool> link_threadpool_;

  bool shares_fabric_host_storage_ = false;
  // Worker threads borrow these flags; keep them alive until servers stop.
  std::vector<std::atomic<bool>> worker_ready_;
  std::vector<std::unique_ptr<WorkerServer>> worker_servers_;
};

}  // namespace xllm

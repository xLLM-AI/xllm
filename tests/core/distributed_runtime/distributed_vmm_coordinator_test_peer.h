/* Copyright 2026 The xLLM Authors.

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

#include <folly/ScopeGuard.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/worker_memory_client.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator_impl.h"

namespace xllm {

class DistributedVmmCoordinatorTestPeer final {
 public:
  static std::unique_ptr<VmmKVPageAllocatorImpl> swap_allocator(
      DistributedVmmCoordinator& coordinator,
      std::unique_ptr<VmmKVPageAllocatorImpl> replacement) {
    coordinator.kv_cache_pages_.swap(replacement);
    return replacement;
  }

  static auto connect_weight_workers(DistributedVmmCoordinator& coordinator,
                                     const std::string& address) {
    auto previous = std::move(coordinator.clients_);
    auto restore = folly::makeGuard(
        [&coordinator, clients = std::move(previous)]() mutable {
          coordinator.clients_ = std::move(clients);
        });
    coordinator.clients_.reserve(coordinator.world_size_);
    for (int32_t rank = 0; rank < coordinator.world_size_; ++rank) {
      coordinator.clients_.emplace_back(std::make_shared<WorkerMemoryClient>(
          rank, address, torch::Device(torch::kCPU)));
    }
    return restore;
  }

  static int32_t set_world_size(DistributedVmmCoordinator& coordinator,
                                int32_t world_size) {
    const int32_t previous = coordinator.world_size_;
    coordinator.world_size_ = world_size;
    return previous;
  }

  static void connect(DistributedVmmCoordinator& coordinator,
                      const std::vector<std::string>& addresses) {
    const int32_t count = static_cast<int32_t>(addresses.size());
    coordinator.configure_workers(count, /*dp_size=*/1, /*tp_size=*/count);
    for (int32_t worker = 0; worker < count; ++worker) {
      coordinator.clients_.emplace_back(std::make_shared<WorkerMemoryClient>(
          worker, addresses[worker], torch::Device(torch::kCPU)));
    }
  }

  static std::shared_ptr<DistributedVmmCoordinator> create() {
    return std::shared_ptr<DistributedVmmCoordinator>(
        new DistributedVmmCoordinator(),
        [](DistributedVmmCoordinator* coordinator) { delete coordinator; });
  }

  static void refresh_worker_capacity_snapshot(
      DistributedVmmCoordinator& coordinator) {
    coordinator.refresh_worker_capacity_snapshot();
  }

  static void configure_node(DistributedVmmCoordinator& coordinator,
                             int32_t node_rank) {
    coordinator.configure_workers(
        /*world_size=*/2, /*dp_size=*/1, /*tp_size=*/2);
    coordinator.node_rank_ = node_rank;
  }

  static bool has_worker_capacity_tracking(
      DistributedVmmCoordinator& coordinator) {
    std::lock_guard<std::mutex> lock(coordinator.mutex_);
    return std::any_of(coordinator.worker_allocatable_pages_.begin(),
                       coordinator.worker_allocatable_pages_.end(),
                       [](size_t pages) { return pages != 0; }) ||
           coordinator.capacity_refresh_running_ ||
           coordinator.capacity_refresh_thread_.joinable();
  }
};

}  // namespace xllm

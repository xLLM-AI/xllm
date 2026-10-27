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

#include "core/distributed_runtime/kv_capacity_planner.h"

#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <tuple>
#include <utility>

#include "core/common/metrics.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/allocator/vmm_arena_capacity.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_client.h"
#include "models/model_registry.h"

namespace xllm {

KVCapacityPlanner::KVCapacityPlanner(
    const ModelArgs& model_args,
    const runtime::Options& options,
    torch::ScalarType dtype,
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    int64_t reserved_memory_bytes)
    : model_args_(model_args),
      options_(options),
      worker_clients_(worker_clients),
      dtype_(dtype),
      world_size_(
          get_workers_per_dp_rank(worker_clients.size(), options.dp_size()) /
          options.cp_size()),
      reserved_memory_bytes_(reserved_memory_bytes) {}

KVCacheEstimateContext KVCapacityPlanner::observe_memory() const {
  KVCacheEstimateContext context;
  context.dtype = dtype_;
  context.world_size = world_size_;
  context.reserved_memory_bytes = reserved_memory_bytes_;
  context.linear_state_cache_block_limit =
      get_npu_linear_state_cache_block_limit(model_args_.model_type());
  const KVCacheConfig& config = KVCacheConfig::get_instance();
  const auto& phy_pool = PhysicalPagePool::get_instance();
  if (config.enable_vmm_kvcache() && phy_pool.is_initialized()) {
    context.virtual_memory_cache_size =
        static_cast<int64_t>(phy_pool.num_total()) *
        config.phy_page_granularity_size();
  } else {
    CHECK(!worker_clients_.empty()) << "KV cache estimation requires workers";
    std::vector<folly::SemiFuture<std::tuple<int64_t, int64_t>>> futures;
    futures.reserve(worker_clients_.size());
    for (const auto& worker : worker_clients_) {
      futures.emplace_back(worker->estimate_kv_cache_capacity_async());
    }
    auto results = folly::collectAll(futures).get();
    context.worker_memory.reserve(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
      CHECK(results[i].hasValue())
          << "Failed to estimate KV cache capacity for worker: " << i;
      const auto& [available_memory, total_memory] = results[i].value();
      context.worker_memory.emplace_back(
          KVCacheMemorySnapshot{available_memory, total_memory});
    }
    if (config.enable_vmm_kvcache()) {
      const int64_t encoder_bytes =
          options_.encoder_cache_size_bytes(model_args_);
      int64_t initial_bytes = std::numeric_limits<int64_t>::max();
      for (const KVCacheMemorySnapshot& memory : context.worker_memory) {
        const VmmArenaCapacity arena = calculate_vmm_arena_capacity(
            memory.available_memory,
            memory.total_memory,
            config.max_memory_utilization(),
            config.vmm_elastic(),
            config.max_cache_size(),
            reserved_memory_bytes_ + encoder_bytes);
        initial_bytes = std::min(initial_bytes, arena.initial_bytes);
      }
      // Persistent states must fit startup memory, rather than the larger
      // virtual arena that an elastic pool can grow into later.
      context.virtual_memory_cache_size = initial_bytes;
    }
  }
  return context;
}

std::optional<VmmKVLayout> KVCapacityPlanner::prepare_virtual_memory(
    const runtime::Options& options,
    KVCacheCapacity& target,
    const KVCacheCapacity* draft,
    const std::function<size_t(int64_t)>& prepare_pool) {
  const auto& config = KVCacheConfig::get_instance();
  if (!config.enable_vmm_kvcache()) {
    return std::nullopt;
  }

  CHECK(Platform::is_npu() && !options.devices().empty() &&
        std::all_of(options.devices().begin(),
                    options.devices().end(),
                    [](const torch::Device& device) {
                      return device.is_privateuseone();
                    }))
      << "Virtual KV cache requires NPU devices";
  CHECK(!config.enable_shared_kv_cache())
      << "Virtual memory cannot use static shared KV cache slabs";

  VmmKVLayout layout(target);
  int64_t state_bytes = target.linear_cache_size_in_bytes();
  const bool virtual_weights = LoadConfig::get_instance().enable_vmm_weights();
  if (draft != nullptr) {
    CHECK(!virtual_weights &&
          SpeculativeConfig::is_mtp_algorithm(options.speculative_algorithm()))
        << "Virtual KV cache requires co-located MTP without virtual weights";
    layout.append(VmmKVLayout(*draft));
    state_bytes += draft->linear_cache_size_in_bytes();
  }
  CHECK(!virtual_weights || state_bytes == 0)
      << "Virtual weight memory does not support hybrid linear-state caches.";

  const size_t page_size = config.phy_page_granularity_size();
  if (options.enable_disagg_pd() ||
      options.instance_role() != InstanceRole::DEFAULT) {
    CHECK(draft == nullptr && options.cache_namespace() == CacheNamespace::MAIN)
        << "Virtual memory PD requires the main cache namespace only";
    CHECK_EQ(state_bytes, 0)
        << "Virtual memory PD supports only K/V/INDEX tensors";
    layout.validate_pd_page_size(page_size);
  }

  // Page alignment depends on the combined target and draft tensor widths.
  const size_t pages_per_group = layout.physical_pages(page_size);
  const size_t blocks_per_group =
      layout.page_layout(page_size).blocks_per_page();
  const size_t total_pages = prepare_pool(state_bytes);
  target
      .n_blocks(static_cast<int64_t>(total_pages / pages_per_group *
                                     blocks_per_group))
      .cache_size_in_bytes(static_cast<int64_t>(total_pages) * page_size +
                           state_bytes);
  return layout;
}

KVCacheCapacity KVCapacityPlanner::estimate() const {
  return KVCacheEstimator(model_args_).estimate(options_, observe_memory());
}

KVCachePlan KVCapacityPlanner::plan(const KVCacheCapacity* draft) const {
  KVCachePlan plan;
  plan.capacity = estimate();
  plan.vmm_layout = prepare_virtual_memory(
      options_, plan.capacity, draft, [this](int64_t state_bytes) {
        auto& coordinator = DistributedVmmCoordinator::get_instance();
        coordinator.prepare_kv_cache_pool(
            options_,
            world_size_,
            worker_clients_.size(),
            state_bytes,
            options_.encoder_cache_size_bytes(model_args_));
        return coordinator.get_num_total_phy_pages();
      });
  if (draft && !plan.vmm_layout &&
      !plan.capacity.model_layout()->is_grouped()) {
    plan.capacity = estimate_speculative_kv_cache_capacity(
        std::move(plan.capacity), *draft);
  }
  GAUGE_SET(total_kv_cache_size_in_kilobytes,
            plan.capacity.cache_size_in_bytes() / 1024);
  return plan;
}

}  // namespace xllm

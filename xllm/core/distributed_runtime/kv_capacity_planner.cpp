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
#include <utility>

#include "core/common/metrics.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/allocator/vmm_arena_capacity.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "models/model_registry.h"

namespace xllm {

KVCacheAllocation KVCachePlan::bind(KVCacheShape shape) const {
  KVCacheAllocation allocation{
      std::move(shape), capacity.model_layout(), nullptr};
  if (!draft_capacity) {
    return allocation;
  }

  // The managers supply common page IDs. Only the target owns the static
  // slabs, while the draft binds its own layers to their reserved views.
  KVCacheCapacity draft = *draft_capacity;
  draft.n_blocks(capacity.n_blocks())
      .shared_draft_layers(capacity.shared_draft_layers());
  if (draft.kpool_tail_slot_size() > 0) {
    draft.num_linear_state_blocks(capacity.num_linear_state_blocks());
  }
  const auto& layout = draft.model_layout();
  KVCacheShape draft_shape(layout->is_grouped() ? capacity : draft, *layout);
  draft_shape.set_shared_fabric_host_storage(
      allocation.shape.shared_fabric_host_storage());
  allocation.draft = std::make_shared<KVCacheAllocation>(
      KVCacheAllocation{std::move(draft_shape), layout, nullptr});
  return allocation;
}

KVCapacityPlanner::KVCapacityPlanner(const ModelArgs& model_args,
                                     const runtime::Options& options,
                                     torch::ScalarType dtype,
                                     const DistributedWorkerManager& workers,
                                     int64_t reserved_memory_bytes)
    : model_args_(model_args),
      options_(options),
      workers_(workers),
      dtype_(dtype),
      reserved_memory_bytes_(reserved_memory_bytes) {}

KVCacheEstimateContext KVCapacityPlanner::observe_memory() const {
  KVCacheEstimateContext context;
  context.dtype = dtype_;
  context.world_size =
      get_workers_per_dp_rank(workers_.num_workers(), options_.dp_size()) /
      options_.cp_size();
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
    context.worker_memory = workers_.query_worker_memory();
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

KVCacheCapacity KVCapacityPlanner::estimate(
    int64_t shared_kpool_tail_len) const {
  auto context = observe_memory();
  context.shared_kpool_tail_len = shared_kpool_tail_len;
  return estimate_kv_cache_capacity(model_args_, options_, context);
}

KVCachePlan KVCapacityPlanner::plan(
    const KVCapacityPlanner* draft_planner) const {
  const auto& config = KVCacheConfig::get_instance();
  const bool vmm = config.enable_vmm_kvcache();
  const bool pd = options_.enable_disagg_pd() ||
                  options_.instance_role() != InstanceRole::DEFAULT;
  if (vmm) {
    CHECK(Platform::is_npu() && !options_.devices().empty() &&
          std::all_of(options_.devices().begin(),
                      options_.devices().end(),
                      [](const torch::Device& device) {
                        return device.is_privateuseone();
                      }))
        << "Virtual KV cache requires NPU devices";
    CHECK(!config.enable_shared_kv_cache())
        << "Virtual memory cannot use static shared KV cache slabs";

    if (pd) {
      CHECK(!draft_planner &&
            options_.cache_namespace() == CacheNamespace::MAIN)
          << "Virtual memory PD requires the main cache namespace only";
    }
    if (draft_planner) {
      CHECK(
          !LoadConfig::get_instance().enable_vmm_weights() &&
          SpeculativeConfig::is_mtp_algorithm(options_.speculative_algorithm()))
          << "Virtual KV cache requires co-located MTP without virtual weights";
    }
  }
  KVCachePlan plan;
  plan.capacity = estimate();
  if (draft_planner) {
    plan.draft_capacity =
        draft_planner->estimate(plan.capacity.kpool_tail_len());
  }
  const auto& draft = plan.draft_capacity;
  if (vmm) {
    auto& target = plan.capacity;
    VmmKVLayout layout(target);
    if (draft) {
      layout.append(VmmKVLayout(*draft));
    }
    const int64_t resident_bytes = layout.resident_bytes();
    if (resident_bytes) {
      CHECK(!LoadConfig::get_instance().enable_vmm_weights())
          << "Virtual weight memory does not support hybrid linear-state "
             "caches.";
      CHECK(!pd) << "Virtual memory PD supports only K/V/INDEX tensors";
    }
    const auto page_size = config.phy_page_granularity_size();
    if (pd) {
      layout.validate_pd_page_size(page_size);
    }
    plan.vmm_layout = layout.page_layout(page_size);
    auto& coordinator = DistributedVmmCoordinator::get_instance();
    coordinator.prepare_kv_cache_pool(
        options_,
        workers_.num_workers(),
        resident_bytes,
        options_.encoder_cache_size_bytes(model_args_));
    const auto total_pages = coordinator.get_num_total_phy_pages();
    target.n_blocks(plan.vmm_layout->block_capacity(total_pages))
        .cache_size_in_bytes(static_cast<int64_t>(total_pages) * page_size +
                             resident_bytes);
  } else if (draft && !plan.capacity.model_layout()->is_grouped()) {
    plan.capacity = estimate_speculative_kv_cache_capacity(
        std::move(plan.capacity), *draft);
  }
  GAUGE_SET(total_kv_cache_size_in_kilobytes,
            plan.capacity.cache_size_in_bytes() / 1024);
  return plan;
}

}  // namespace xllm

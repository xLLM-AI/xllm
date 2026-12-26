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
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/framework/allocator/vmm_arena_capacity.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/parallel_state/parallel_topology.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_client.h"
#include "core/util/tensor_options.h"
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

KVCapacityPlanner::KVCapacityPlanner(
    const ModelArgs& model_args,
    const runtime::Options& options,
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    MasterStatus master_status)
    : model_args_(model_args),
      options_(options),
      worker_clients_(worker_clients),
      dtype_(util::parse_dtype(model_args.dtype(), options.devices().front())),
      master_status_(master_status) {
  const auto workers_per_dp = parallel_state::get_workers_per_dp_rank(
      worker_clients.size(), options.dp_size());
  CHECK_GT(options.cp_size(), 0);
  CHECK_EQ(workers_per_dp % options.cp_size(), 0);
  tp_size_ = workers_per_dp / options.cp_size();
  CHECK_GT(tp_size_, 0);
}

KVCacheEstimateContext KVCapacityPlanner::observe_memory() const {
  KVCacheEstimateContext context;
  context.dtype = dtype_;
  context.world_size = tp_size_;
  context.linear_state_cache_block_limit =
      get_npu_linear_state_cache_block_limit(model_args_.model_type());
  const KVCacheConfig& config = KVCacheConfig::get_instance();
  if (master_status_.is_sleep() && !config.enable_vmm_kvcache() &&
      LoadConfig::get_instance().enable_vmm_weights()) {
    // Sleeping weights still need their pages at first wakeup.
    context.reserved_memory_bytes =
        DistributedVmmCoordinator::get_instance().get_weight_page_count(
            options_.model_id()) *
        config.phy_page_granularity_size();
  }
  const auto& phy_pool = PhysicalPagePool::get_instance();
  if (config.enable_vmm_kvcache() && phy_pool.is_initialized()) {
    context.virtual_memory_cache_size =
        static_cast<int64_t>(phy_pool.num_total()) *
        config.phy_page_granularity_size();
  } else {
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
        const VmmArenaCapacity arena =
            calculate_vmm_arena_capacity(memory.available_memory,
                                         memory.total_memory,
                                         config.max_memory_utilization(),
                                         config.vmm_elastic(),
                                         config.max_cache_size(),
                                         encoder_bytes);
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
  CHECK(!options.model_id().empty()) << "Virtual KV cache requires a model ID";
  CHECK_EQ(options.layerwise_split_size(), 1)
      << "Virtual KV cache does not support layerwise split";
  CHECK(!config.enable_shared_kv_cache())
      << "Virtual memory cannot use static shared KV cache slabs";

  VmmKVLayout layout(target);
  const bool virtual_weights = LoadConfig::get_instance().enable_vmm_weights();
  if (draft != nullptr) {
    CHECK(!virtual_weights &&
          SpeculativeConfig::is_mtp_algorithm(options.speculative_algorithm()))
        << "Virtual KV cache requires co-located MTP without virtual weights";
    layout.append(VmmKVLayout(*draft));
  }
  const int64_t resident_bytes = layout.resident_bytes();
  CHECK(!virtual_weights || resident_bytes == 0)
      << "Virtual weight memory does not support hybrid linear-state caches.";

  const size_t page_size = config.phy_page_granularity_size();
  if (options.enable_disagg_pd() ||
      options.instance_role() != InstanceRole::DEFAULT) {
    CHECK(draft == nullptr && options.cache_namespace() == CacheNamespace::MAIN)
        << "Virtual memory PD requires the main cache namespace only";
    CHECK(!config.vmm_elastic())
        << "Virtual memory PD requires a fixed pool (--vmm_elastic=false)";
    CHECK_EQ(resident_bytes, 0)
        << "Virtual memory PD supports only K/V/INDEX tensors";
    layout.validate_pd_page_size(page_size);
  }

  // Page alignment depends on the combined target and draft tensor widths.
  const size_t pages_per_group = layout.physical_pages(page_size);
  const size_t blocks_per_group =
      layout.page_layout(page_size).blocks_per_page();
  const size_t total_pages = prepare_pool(resident_bytes);
  CHECK_GE(total_pages, pages_per_group)
      << "Insufficient pages for one KV group";
  target
      .n_blocks(static_cast<int64_t>(total_pages / pages_per_group *
                                     blocks_per_group))
      .cache_size_in_bytes(static_cast<int64_t>(total_pages) * page_size +
                           resident_bytes);
  return layout;
}

KVCacheCapacity KVCapacityPlanner::estimate(
    int64_t shared_kpool_tail_len) const {
  auto context = observe_memory();
  context.shared_kpool_tail_len = shared_kpool_tail_len;
  return KVCacheEstimator(model_args_).estimate(options_, context);
}

void KVCapacityPlanner::plan_shared_cache(KVCachePlan& plan) const {
  auto& target = plan.capacity;
  const auto& draft = *plan.draft_capacity;
  if (target.shared_slot_bytes() > 0) {
    target = plan_shared_static_kv_cache(std::move(target), draft);
    return;
  }
  const auto& layout = *target.model_layout();
  if (layout.is_grouped()) {
    return;
  }
  if (target.kpool_tail_slot_size() > 0 && draft.kpool_tail_slot_size() > 0) {
    target = plan_shared_kpool(std::move(target), draft, model_args_);
    return;
  }
  CHECK_EQ(target.block_size(), draft.block_size());
  const int64_t budget =
      std::min(target.cache_size_in_bytes(), draft.cache_size_in_bytes());
  const int64_t available = budget - target.linear_cache_size_in_bytes() -
                            draft.linear_cache_size_in_bytes();
  const int64_t draft_bytes = standard_block_bytes(draft);
  int64_t blocks;
  if (layout.layerwise_split_size() > 1) {
    blocks =
        estimate_layerwise_split_block_count(layout, available, draft_bytes);
  } else {
    blocks = available / (standard_block_bytes(target) + draft_bytes);
    CHECK_GT(blocks, 0) << "No memory for a shared KV block";
  }
  target.n_blocks(blocks).cache_size_in_bytes(budget);
}

KVCachePlan KVCapacityPlanner::plan(
    const KVCapacityPlanner* draft_planner) const {
  KVCachePlan plan;
  plan.capacity = estimate();
  if (draft_planner) {
    plan.draft_capacity =
        draft_planner->estimate(plan.capacity.kpool_tail_len());
  }
  plan.vmm_layout = prepare_virtual_memory(
      options_,
      plan.capacity,
      plan.draft_capacity ? &*plan.draft_capacity : nullptr,
      [this](int64_t resident_bytes) {
        auto& coordinator = DistributedVmmCoordinator::get_instance();
        coordinator.prepare_kv_cache_pool(
            options_,
            tp_size_,
            worker_clients_.size(),
            resident_bytes,
            options_.encoder_cache_size_bytes(model_args_));
        return coordinator.get_num_total_phy_pages();
      });
  if (draft_planner && !plan.vmm_layout) {
    draft_planner->plan_shared_cache(plan);
  }
  GAUGE_SET(total_kv_cache_size_in_kilobytes,
            plan.capacity.cache_size_in_bytes() / 1024);
  return plan;
}

}  // namespace xllm

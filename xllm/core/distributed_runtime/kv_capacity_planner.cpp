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
#include <tuple>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_client.h"
#include "core/util/tensor_options.h"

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
  const auto& layout = draft.model_layout();
  if (layout->kpool_tail_slot_size() > 0 ||
      (vmm_layout && layout->enable_linear_attention())) {
    draft.num_linear_state_blocks(capacity.num_linear_state_blocks());
  }
  KVCacheShape draft_shape(layout->is_grouped() ? capacity : draft, *layout);
  draft_shape.set_shared_fabric_host_storage(
      allocation.shape.shared_fabric_host_storage());
  allocation.draft = std::make_shared<KVCacheAllocation>(
      KVCacheAllocation{std::move(draft_shape), layout, nullptr});
  return allocation;
}

KVCachePlan KVCapacityPlanner::plan(
    const DistributedWorkerManager& distributed_worker_manager,
    MasterStatus status,
    std::span<const Model> models) {
  const auto& [options, args] = models.front();
  KVCacheEstimateContext context;
  const auto& config = KVCacheConfig::get_instance();
  auto& coordinator = DistributedVmmCoordinator::get_instance();
  const bool virtual_weights = LoadConfig::get_instance().enable_vmm_weights();
  if (virtual_weights && status != MasterStatus::WAKEUP &&
      !config.enable_vmm_kvcache()) {
    context.reserved_memory_bytes =
        coordinator.get_weight_page_count(options.model_id()) *
        config.phy_page_granularity_size();
  }
  context.world_size = distributed_worker_manager.tp_size();
  if (config.enable_vmm_kvcache() && coordinator.is_initialized()) {
    context.virtual_memory_cache_size =
        static_cast<int64_t>(
            coordinator.kv_cache_page_capacity(options.model_id())) *
        config.phy_page_granularity_size();
  } else {
    std::vector<folly::SemiFuture<std::tuple<int64_t, int64_t>>> futures;
    futures.reserve(distributed_worker_manager.num_workers());
    for (const auto& worker : distributed_worker_manager.get_worker_clients()) {
      futures.emplace_back(worker->estimate_kv_cache_capacity_async());
    }
    auto results = folly::collectAll(futures).get();
    context.worker_memory.reserve(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
      CHECK(results[i].hasValue())
          << "Failed to estimate KV cache capacity for worker: " << i;
      const auto& [available_memory, total_memory] = results[i].value();
      context.worker_memory.push_back({available_memory, total_memory});
    }
  }

  KVCachePlan plan;
  for (const auto& [model_options, model_args] : models) {
    context.dtype =
        util::parse_dtype(model_args.dtype(), model_options.devices().front());
    auto& capacity = model_options.is_draft_engine()
                         ? plan.draft_capacity.emplace()
                         : plan.capacity;
    capacity = KVCacheEstimator(model_args).estimate(model_options, context);
    context.shared_kpool_tail_len = capacity.kpool_tail_len();
  }
  plan.vmm_layout = prepare_virtual_memory(
      options,
      plan.capacity,
      plan.draft_capacity ? &*plan.draft_capacity : nullptr,
      [&] {
        if (!virtual_weights) {
          coordinator.init_model_memory(options.model_id(),
                                        distributed_worker_manager,
                                        options.encoder_cache_size_bytes(args));
        }
        return coordinator.kv_cache_page_capacity(options.model_id());
      });
  if (!plan.vmm_layout && plan.draft_capacity) {
    plan.capacity = estimate_speculative_kv_cache_capacity(
        std::move(plan.capacity), *plan.draft_capacity);
  }
  GAUGE_SET(total_kv_cache_size_in_kilobytes,
            plan.capacity.cache_size_in_bytes() / 1024);
  return plan;
}

std::optional<VmmKVLayout> KVCapacityPlanner::prepare_virtual_memory(
    const runtime::Options& options,
    KVCacheCapacity& target,
    const KVCacheCapacity* draft,
    const std::function<size_t()>& prepare_pool) {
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

  const bool virtual_weights = LoadConfig::get_instance().enable_vmm_weights();
  const bool grouped = target.model_layout()->is_grouped();
  const bool pd = options.enable_disagg_pd() ||
                  options.instance_role() != InstanceRole::DEFAULT;
  const bool packed_mla =
      target.model_layout()->enable_mla_kv_cache_quant() ||
      (draft && draft->model_layout()->enable_mla_kv_cache_quant());
  if (packed_mla) {
    CHECK(ModelConfig::is_python_model_impl(options.model_impl()))
        << "Virtual packed MLA requires the Python NPU executor";
    CHECK(!pd && options.cp_size() == 1 &&
          options.host_blocks_factor() <= 1.0 &&
          !options.enable_kvcache_store() && config.kv_events_config().empty())
        << "Virtual packed MLA requires device-only inference without CP";
  }
  if (grouped) {
    const bool source_transfer =
        pd && target.model_layout()->grouped_kv_reuse();
    CHECK((source_transfer ||
           (!pd && options.nnodes() == 1 && options.devices().size() == 1 &&
            options.dp_size() == 1)) &&
          options.host_blocks_factor() <= 1.0 &&
          !options.enable_kvcache_store() && config.kv_events_config().empty())
        << "Virtual DeepSeek V4 history requires local device-only inference "
           "on one NPU";
    CHECK(!draft && options.num_speculative_tokens() == 0)
        << "Virtual DeepSeek V4 history does not support speculative decoding";
    if (options.enable_prefix_cache()) {
      const auto& model = *target.model_layout();
      CHECK_EQ(model.cache_tables().history().size(), 2u)
          << (model.grouped_kv_reuse()
                  ? "DeepSeek V4.1 prefix caching requires both C1 and C2 "
                    "sources"
                  : "DeepSeek V4 prefix caching requires both C4 and C128");
    }
  }
  VmmKVLayout layout(target);
  if (draft != nullptr) {
    CHECK(!pd) << "Virtual memory PD requires the main cache namespace only";
    CHECK(!draft->model_layout()->is_grouped())
        << "Virtual memory does not support a grouped draft cache";
    layout.append(VmmKVLayout(*draft));
  }
  if (virtual_weights && layout.has_recurrent_state()) {
    CHECK(options.cache_namespace() == CacheNamespace::MAIN &&
          options.host_blocks_factor() <= 1.0 &&
          !options.enable_kvcache_store() && config.kv_events_config().empty())
        << "Virtual weights with recurrent state require a device-only main "
           "cache";
  }

  const size_t page_size = config.phy_page_granularity_size();
  if (pd) {
    CHECK(!layout.has_recurrent_state())
        << "Virtual memory PD supports only K/V/INDEX tensors";
    if (!grouped && !config.vmm_elastic()) {
      layout.validate_pd_page_size(page_size);
    }
  }

  // Only flat caches require a common logical page boundary.
  if (!layout.uses_block_mapping()) {
    layout.page_layout(page_size);
  }
  const size_t total_pages = prepare_pool();
  const int64_t blocks =
      static_cast<int64_t>(layout.block_capacity(total_pages, page_size));
  CHECK_GT(blocks, 0)
      << "Virtual KV cache page budget cannot cover a block and padding";
  if (grouped) {
    target.update_history_block_counts(blocks);
  } else {
    target.n_blocks(blocks);
  }
  target.cache_size_in_bytes(static_cast<int64_t>(total_pages) * page_size);
  return layout;
}

}  // namespace xllm

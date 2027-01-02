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
#include "core/framework/allocator/vmm_arena_capacity.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/platform/platform.h"
#include "core/runtime/options.h"
#include "core/runtime/worker_client.h"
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
  if (draft.kpool_tail_slot_size() > 0 ||
      (vmm_layout && draft.num_linear_attention_layers() > 0)) {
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
    torch::ScalarType dtype,
    int64_t world_size,
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    int64_t reserved_memory_bytes)
    : model_args_(model_args),
      options_(options),
      worker_clients_(worker_clients),
      dtype_(dtype),
      world_size_(world_size),
      reserved_memory_bytes_(reserved_memory_bytes) {}

KVCacheEstimateContext KVCapacityPlanner::observe_memory() const {
  KVCacheEstimateContext context;
  context.dtype = dtype_;
  context.world_size = world_size_;
  context.reserved_memory_bytes = reserved_memory_bytes_;
  context.linear_state_cache_block_limit =
      get_npu_linear_state_cache_block_limit(model_args_.model_type());
  const KVCacheConfig& config = KVCacheConfig::get_instance();
  if (config.enable_vmm_kvcache() &&
      DistributedVmmCoordinator::get_instance().is_initialized()) {
    const auto& coordinator = DistributedVmmCoordinator::get_instance();
    context.virtual_memory_cache_size =
        static_cast<int64_t>(
            coordinator.kv_cache_page_capacity(options_.model_id())) *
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
      // Block mappings only reserve padding at startup.
      const bool partitioned =
          is_deepseek_v4_family(model_args_.model_type()) ||
          has_linear_attention_layers(model_args_) ||
          (model_args_.enable_mla() &&
           util::enable_mla_packed_c8(options_.kv_cache_dtype() == "int8",
                                      model_args_.model_type()));
      int64_t budget = std::numeric_limits<int64_t>::max();
      for (const KVCacheMemorySnapshot& memory : context.worker_memory) {
        const VmmArenaCapacity arena = calculate_vmm_arena_capacity(
            memory.available_memory,
            memory.total_memory,
            config.max_memory_utilization(),
            config.vmm_elastic(),
            config.max_cache_size(),
            reserved_memory_bytes_ + encoder_bytes);
        budget = std::min(
            budget, partitioned ? arena.maximum_bytes : arena.initial_bytes);
      }
      context.virtual_memory_cache_size = budget;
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
    CHECK(!draft && options.cache_namespace() == CacheNamespace::MAIN &&
          options.num_speculative_tokens() == 0)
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
  if (draft != nullptr) {
    CHECK(!draft->model_layout()->is_grouped())
        << "Virtual memory does not support a grouped draft cache";
    CHECK(!virtual_weights &&
          SpeculativeConfig::is_mtp_algorithm(options.speculative_algorithm()))
        << "Virtual KV cache requires co-located MTP without virtual weights";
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
    CHECK(draft == nullptr && options.cache_namespace() == CacheNamespace::MAIN)
        << "Virtual memory PD requires the main cache namespace only";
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
  const size_t total_pages = prepare_pool(/*resident_bytes=*/0);
  const int64_t blocks =
      static_cast<int64_t>(layout.block_capacity(total_pages, page_size));
  if (packed_mla) {
    CHECK_GT(blocks, 0)
        << "Page budget cannot cover packed MLA history and padding";
  }
  if (layout.has_recurrent_state()) {
    CHECK_GT(blocks, 0)
        << "Page budget cannot cover recurrent state, history and padding";
  }
  if (grouped) {
    CHECK_GT(blocks, 0)
        << "DeepSeek V4 page budget cannot cover windows, history and padding";
    for (const auto& slot : target.model_layout()->cache_tables().history()) {
      const int64_t count = blocks / slot.compression_ratio;
      switch (slot.pool) {
        case BlockType::C1:
          target.c1_count(count);
          break;
        case BlockType::C2:
          target.c2_count(count);
          break;
        case BlockType::C4:
          target.c4_count(count);
          break;
        case BlockType::C128:
          target.c128_count(count);
          break;
        default:
          LOG(FATAL) << "Unsupported history pool";
      }
    }
  }
  target.n_blocks(blocks).cache_size_in_bytes(
      static_cast<int64_t>(total_pages) * page_size);
  return layout;
}

KVCacheCapacity KVCapacityPlanner::estimate(
    int64_t shared_kpool_tail_len) const {
  auto context = observe_memory();
  context.shared_kpool_tail_len = shared_kpool_tail_len;
  auto capacity = KVCacheEstimator(model_args_).estimate(options_, context);
  if (context.virtual_memory_cache_size &&
      capacity.enable_mla_kv_cache_quant()) {
    CHECK(has_dsa_indexer(model_args_) && model_args_.kv_lora_rank() > 0 &&
          model_args_.qk_rope_head_dim() > 0)
        << "Virtual packed MLA requires a sparse indexer, latent KV and RoPE";
  }
  return capacity;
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
            world_size_,
            worker_clients_.size(),
            resident_bytes,
            options_.encoder_cache_size_bytes(model_args_));
        return coordinator.kv_cache_page_capacity(options_.model_id());
      });
  GAUGE_SET(total_kv_cache_size_in_kilobytes,
            plan.capacity.cache_size_in_bytes() / 1024);
  return plan;
}

}  // namespace xllm

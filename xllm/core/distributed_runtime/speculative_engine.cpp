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

#include "speculative_engine.h"

#include <glog/logging.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/distributed_vmm_coordinator.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/speculative/draft_config.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/util/tensor_options.h"
#include "llm_engine.h"
#include "util/utils.h"
#include "vlm_engine.h"

namespace xllm {

template <typename TargetEngine>
SpeculativeEngineBase<TargetEngine>::~SpeculativeEngineBase() = default;

template <typename TargetEngine>
SpeculativeEngineBase<TargetEngine>::SpeculativeEngineBase(
    const runtime::Options& options)
    : distributed_worker_manager_(
          std::make_shared<DistributedWorkerManager>(options)),
      engine_(std::make_unique<TargetEngine>(options,
                                             distributed_worker_manager_)) {}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::init(MasterStatus master_status) {
  return init(master_status, /*prepare_model=*/{});
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::init(
    MasterStatus master_status,
    const LLMEngine::ModelInitCallback& prepare_model,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  const auto& draft_model_path = engine_->options().draft_model_path().value();
  if constexpr (std::is_same_v<TargetEngine, LLMEngine>) {
    if (!engine_->init_model(master_status, prepare_model)) {
      return false;
    }
  } else {
    if (!engine_->init_model(master_status)) {
      return false;
    }
  }

  model_args_ = engine_->model_args();
  runtime::Options draft_options = engine_->options();
  draft_options.model_path(draft_model_path)
      .backend(/*value=*/"llm")
      .cache_namespace(/*cache_namespace=*/CacheNamespace::SPEC_DRAFT);
  auto draft_loader = ModelLoader::create(
      draft_options.model_path(),
      draft_options.backend(),
      build_draft_model_args_adapter(draft_options.speculative_algorithm(),
                                     draft_options.model_impl(),
                                     &model_args_));
  const ModelArgs draft_model_args = draft_loader->model_args();
  draft_options.validate(draft_model_args.model_type());
  const torch::ScalarType draft_dtype = util::parse_dtype(
      draft_model_args.dtype(), draft_options.devices().front());
  if (prepare_model && !prepare_model(*draft_loader,
                                      draft_model_args.n_layers(),
                                      engine_->dp_size_,
                                      engine_->dp_local_tp_size_,
                                      /*master_status=*/MasterStatus::WAKEUP)) {
    return false;
  }
  if (!distributed_worker_manager_->init_model(
          draft_options.model_path(),
          draft_options.random_seed(),
          /*master_status=*/MasterStatus::WAKEUP)) {
    return false;
  }

  draft_loader.reset();

  if (model_args_.max_position_embeddings() !=
      draft_model_args.max_position_embeddings()) {
    LOG(WARNING) << "draft and target models have different max context "
                    "lengths, draft max_position_embeddings: "
                 << draft_model_args.max_position_embeddings()
                 << ", target max_position_embeddings: "
                 << model_args_.max_position_embeddings()
                 << ", using the minimum between them";
    model_args_.max_position_embeddings() =
        std::min(model_args_.max_position_embeddings(),
                 draft_model_args.max_position_embeddings());
  }

  engine_->eplb_controller_ =
      EplbController::create(engine_->model_args(),
                             static_cast<int32_t>(engine_->worker_clients_num_),
                             engine_->options_.ep_size(),
                             engine_->options_.eplb_controller_config());
  engine_->forward_input_factory_->set_eplb_controller(
      engine_->eplb_controller_.get());
  const KVCapacityPlanner draft_planner(draft_model_args,
                                        draft_options,
                                        draft_dtype,
                                        engine_->dp_local_tp_size_,
                                        engine_->worker_clients_);
  return allocate_kv_cache(
      draft_model_args, draft_planner, std::move(transfer_coordinator));
}

template <typename TargetEngine>
bool SpeculativeEngineBase<TargetEngine>::allocate_kv_cache(
    const ModelArgs& draft_model_args,
    const KVCapacityPlanner& draft_planner,
    std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator) {
  const bool shared_vmm = KVCacheConfig::get_instance().enable_vmm_kvcache();
  KVCacheCapacity target_kv_cache_cap =
      engine_->estimate_kv_cache_capacity(!shared_vmm);
  std::optional<VmmKVLayout> shared_vmm_layout;
  const auto allocate_target_cache = [&] {
    const VmmKVLayout* layout =
        shared_vmm_layout ? &*shared_vmm_layout : nullptr;
    return engine_->allocate_kv_cache(
        target_kv_cache_cap, std::move(transfer_coordinator), layout);
  };

  KVCacheCapacity draft_kv_cache_cap = draft_planner.plan(!shared_vmm);
  if (target_kv_cache_cap.shared_slot_bytes() > 0) {
    target_kv_cache_cap = plan_shared_static_kv_cache(
        std::move(target_kv_cache_cap), draft_kv_cache_cap);
    return allocate_target_cache();
  }

  int64_t shared_vmm_blocks = 0;
  if (shared_vmm) {
    shared_vmm_layout.emplace(target_kv_cache_cap);
    VmmKVLayout draft_layout(draft_kv_cache_cap);
    shared_vmm_layout->append(std::move(draft_layout));
    const int64_t reserved_state_bytes =
        target_kv_cache_cap.linear_cache_size_in_bytes() +
        draft_kv_cache_cap.linear_cache_size_in_bytes();
    auto& coordinator = DistributedVmmCoordinator::get_instance();
    coordinator.prepare_kv_cache_pool(
        engine_->options_,
        engine_->dp_local_tp_size_,
        engine_->worker_clients_.size(),
        reserved_state_bytes,
        engine_->options_.encoder_cache_size_bytes(model_args_));
    const KVCacheConfig& config = KVCacheConfig::get_instance();
    const size_t total_pages = coordinator.get_num_total_phy_pages();
    const int64_t pool_bytes =
        static_cast<int64_t>(total_pages) * config.phy_page_granularity_size();
    const size_t n_blocks = shared_vmm_layout->block_capacity(
        total_pages, config.phy_page_granularity_size());
    shared_vmm_blocks = static_cast<int64_t>(n_blocks);
    // Report the combined budget, while paged K/V block capacity depends only
    // on the pool. Persistent states have already been reserved outside it.
    target_kv_cache_cap.cache_size_in_bytes(pool_bytes + reserved_state_bytes);
    draft_kv_cache_cap.cache_size_in_bytes(pool_bytes + reserved_state_bytes);
  }

  // Keep the grouped KV page counts and the block managers in sync.
  if (target_kv_cache_cap.c1_count() > 0 ||
      target_kv_cache_cap.c2_count() > 0 ||
      target_kv_cache_cap.c4_count() > 0 ||
      target_kv_cache_cap.c128_count() > 0) {
    return allocate_target_cache();
  }

  if (target_kv_cache_cap.kpool_tail_slot_size() > 0 &&
      draft_kv_cache_cap.kpool_tail_slot_size() > 0) {
    target_kv_cache_cap = plan_shared_kpool(
        std::move(target_kv_cache_cap), draft_kv_cache_cap, draft_model_args);
    return allocate_target_cache();
  }

  const int64_t kv_cache_size =
      std::min(target_kv_cache_cap.cache_size_in_bytes(),
               draft_kv_cache_cap.cache_size_in_bytes());

  // Target and draft run on the same device list, so they share a common KV
  // cache budget.
  const int64_t n_blocks =
      shared_vmm ? shared_vmm_blocks
                 : calculate_kv_cache(target_kv_cache_cap, draft_kv_cache_cap);
  CHECK_GT(n_blocks, 0) << "no memory for kv cache";

  target_kv_cache_cap.n_blocks(n_blocks).cache_size_in_bytes(kv_cache_size);
  return allocate_target_cache();
}

// TODO: support dp batches later
template <typename TargetEngine>
ForwardOutput SpeculativeEngineBase<TargetEngine>::step(BatchGroup& batches) {
  return engine_->step(batches);
}

template <typename TargetEngine>
int64_t SpeculativeEngineBase<TargetEngine>::calculate_kv_cache(
    const KVCacheCapacity& target_kv_cache_cap,
    const KVCacheCapacity& draft_kv_cache_cap) const {
  const int64_t block_size = target_kv_cache_cap.block_size();
  CHECK_EQ(block_size, draft_kv_cache_cap.block_size())
      << "target and draft kv cache block size must be the same";

  const int64_t cache_size_in_bytes =
      std::min(target_kv_cache_cap.cache_size_in_bytes(),
               draft_kv_cache_cap.cache_size_in_bytes());
  const int64_t linear_cache_size_in_bytes =
      target_kv_cache_cap.linear_cache_size_in_bytes() +
      draft_kv_cache_cap.linear_cache_size_in_bytes();
  CHECK_GT(cache_size_in_bytes, linear_cache_size_in_bytes)
      << "no memory left for speculative full-attention kv cache after "
         "reserving target and draft state caches, cache_size: "
      << cache_size_in_bytes
      << ", linear_cache_size: " << linear_cache_size_in_bytes;

  CHECK_GT(target_kv_cache_cap.slot_size() +
               target_kv_cache_cap.index_slot_size() +
               target_kv_cache_cap.scale_slot_size(),
           0)
      << "target full-attention kv cache slot size must be greater than 0";
  CHECK_GT(draft_kv_cache_cap.slot_size() +
               draft_kv_cache_cap.index_slot_size() +
               draft_kv_cache_cap.scale_slot_size(),
           0)
      << "draft full-attention kv cache slot size must be greater than 0";

  const int64_t target_full_attention_layers =
      std::max<int64_t>(target_kv_cache_cap.num_full_attention_layers(), 1);
  // Draft model has no linear-attention layers in the current MTP/Eagle path.
  const int64_t draft_full_attention_layers = draft_kv_cache_cap.n_layers();
  const int64_t target_full_attention_block_size_in_bytes =
      block_size * (target_full_attention_layers *
                    (target_kv_cache_cap.slot_size() +
                     target_kv_cache_cap.scale_slot_size())) +
      target_kv_cache_cap.num_indexer_layers() *
          target_kv_cache_cap.index_block_bytes();
  // The draft KV cache is allocated from the draft's own KVCacheShape, so its
  // per-block cost uses the draft's own slot size, which may exceed the
  // target's (e.g. a full-attention draft against an MLA target).
  const int64_t draft_full_attention_block_size_in_bytes =
      block_size * (draft_full_attention_layers *
                    (draft_kv_cache_cap.slot_size() +
                     draft_kv_cache_cap.scale_slot_size())) +
      draft_kv_cache_cap.num_indexer_layers() *
          draft_kv_cache_cap.index_block_bytes();
  const int32_t layerwise_split_size =
      engine_->options().layerwise_split_size();
  if (layerwise_split_size > 1) {
    return estimate_layerwise_split_block_count(
        *target_kv_cache_cap.model_layout(),
        layerwise_split_size,
        target_kv_cache_cap,
        cache_size_in_bytes - linear_cache_size_in_bytes,
        draft_full_attention_block_size_in_bytes);
  }
  const int64_t full_attention_block_size_in_bytes =
      target_full_attention_block_size_in_bytes +
      draft_full_attention_block_size_in_bytes;
  CHECK_GT(full_attention_block_size_in_bytes, 0)
      << "speculative kv cache block size in bytes must be greater than 0";

  return (cache_size_in_bytes - linear_cache_size_in_bytes) /
         full_attention_block_size_in_bytes;
}

template <typename TargetEngine>
std::vector<RawForwardOutput>
SpeculativeEngineBase<TargetEngine>::collect_step_outputs(
    const BatchGroup& batch) {
  return engine_->collect_step_outputs(batch);
}

template class SpeculativeEngineBase<LLMEngine>;
template class SpeculativeEngineBase<VLMEngine>;

}  // namespace xllm

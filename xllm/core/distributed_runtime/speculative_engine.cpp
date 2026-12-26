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
#include <type_traits>
#include <utility>

#include "core/common/types.h"
#include "core/distributed_runtime/kv_capacity_planner.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/model_loader/model_loader.h"
#include "core/framework/speculative/draft_config.h"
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
                                        *distributed_worker_manager_);
  return engine_->allocate_kv_cache(std::move(transfer_coordinator),
                                    &draft_planner);
}

// TODO: support dp batches later
template <typename TargetEngine>
ForwardOutput SpeculativeEngineBase<TargetEngine>::step(BatchGroup& batches) {
  return engine_->step(batches);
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

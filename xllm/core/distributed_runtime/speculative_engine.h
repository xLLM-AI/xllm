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

#include <memory>
#include <vector>

#include "core/distributed_runtime/llm_engine.h"
#include "core/framework/speculative/eagle_draft_input.h"

namespace xllm {

class KVCacheCapacity;

class SpeculativeEngine final : public Engine {
 public:
  explicit SpeculativeEngine(std::unique_ptr<LLMEngine> target);

  bool init(MasterStatus master_status) override;

  bool init(MasterStatus master_status,
            const LLMEngine::ModelInitCallback& prepare_target,
            const LLMEngine::ModelInitCallback& prepare_draft,
            std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator =
                nullptr);

  // step the engine forward
  ForwardOutput step(BatchGroup& batch);

  const Tokenizer* tokenizer() const override { return engine_->tokenizer(); }

  KVCacheManager* kv_cache_manager() const override {
    return engine_->kv_cache_manager();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  bool accepts_eagle_draft(const EagleDraftInput& input) const override {
    return input.valid_handoff(
        draft_vocab_size_, draft_hidden_size_, draft_dtype_);
  }

  // Return the options used by the target engine.
  const runtime::Options& options() const { return engine_->options(); }

  std::shared_ptr<DistributedWorkerManager> get_distributed_worker_manager()
      const {
    return engine_->get_distributed_worker_manager();
  }

  const TokenizerArgs& tokenizer_args() const override {
    return engine_->tokenizer_args();
  }

  // Target and draft share workers, so profile their processes only once.
  bool start_profile() override { return engine_->start_profile(); }

  bool stop_profile() override { return engine_->stop_profile(); }

  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch);

 private:
  bool allocate_kv_cache(
      const ModelArgs& draft_model_args,
      const KVCapacityPlanner& draft_planner,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);

  int64_t calculate_kv_cache(const KVCacheCapacity& target_kv_cache_cap,
                             const KVCacheCapacity& draft_kv_cache_cap) const;

  std::unique_ptr<LLMEngine> engine_;
  ModelArgs model_args_;
  int64_t draft_vocab_size_ = 0;
  int64_t draft_hidden_size_ = 0;
  torch::ScalarType draft_dtype_ = torch::ScalarType::Undefined;
};

}  // namespace xllm

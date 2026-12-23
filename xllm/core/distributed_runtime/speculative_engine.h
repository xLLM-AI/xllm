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

#include "common/macros.h"
#include "engine.h"
#include "framework/batch/batch_group.h"
#include "framework/model/model_args.h"
#include "framework/tokenizer/tokenizer.h"
#include "framework/tokenizer/tokenizer_args.h"
#include "llm_engine.h"
#include "vlm_engine.h"

namespace xllm {

template <typename TargetEngine>
class SpeculativeEngineBase : public Engine {
 public:
  explicit SpeculativeEngineBase(const runtime::Options& options);

  bool init(MasterStatus master_status,
            const ModelInitCallback& prepare_model,
            std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);

  ForwardOutput step(BatchGroup& batch) { return engine_->step(batch); }

  const Tokenizer* tokenizer() const override { return engine_->tokenizer(); }

  KVCacheManager* kv_cache_manager() const override {
    return engine_->kv_cache_manager();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const runtime::Options& options() const { return engine_->options(); }

  std::shared_ptr<DistributedWorkerManager> get_distributed_worker_manager()
      const {
    return engine_->get_distributed_worker_manager();
  }

  const TokenizerArgs& tokenizer_args() const override {
    return engine_->tokenizer_args();
  }

  bool start_profile() override { return engine_->start_profile(); }

  bool stop_profile() override { return engine_->stop_profile(); }

  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch) {
    return engine_->collect_step_outputs(batch);
  }

 private:
  std::unique_ptr<TargetEngine> engine_;
  ModelArgs model_args_;
};

}  // namespace xllm

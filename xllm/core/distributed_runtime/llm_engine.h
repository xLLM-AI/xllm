/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <optional>
#include <string>
#include <vector>

#include "common/types.h"
#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/runtime/forward_params.h"
#include "engine.h"
#include "framework/batch/batch_group.h"
#include "framework/batch/forward_input_factory.h"

namespace xllm {

class EplbController;
class KVTransferCoordinatorBase;
class KVCapacityPlanner;

class TokenEngine : public Engine {
 public:
  ~TokenEngine() override;

  const runtime::Options& options() const { return options_; }

  bool init(MasterStatus master_status,
            const ModelInitCallback& prepare_model,
            std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);

  std::shared_ptr<DistributedWorkerManager> get_distributed_worker_manager()
      const {
    return distributed_worker_manager_;
  }

  bool start_profile() override;

  bool stop_profile() override;

 private:
  template <typename TargetEngine>
  friend class SpeculativeEngineBase;
  std::optional<KVCapacityPlanner> init_model(
      MasterStatus master_status,
      const ModelInitCallback& prepare_model);
  bool allocate_kv_cache(
      const KVCapacityPlanner& planner,
      std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator,
      const KVCapacityPlanner* draft = nullptr);

 protected:
  explicit TokenEngine(const runtime::Options& options);
  std::vector<RawForwardOutput> execute_step(BatchGroup& batch);

  runtime::Options options_;

  std::unique_ptr<ForwardInputFactory> forward_input_factory_;

  std::shared_ptr<DistributedWorkerManager> distributed_worker_manager_;

  std::unique_ptr<EplbController> eplb_controller_;
};

class LLMEngine : public TokenEngine {
 public:
  explicit LLMEngine(const runtime::Options& options) : TokenEngine(options) {}

  ForwardOutput step(BatchGroup& batch);
  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch);
};

}  // namespace xllm

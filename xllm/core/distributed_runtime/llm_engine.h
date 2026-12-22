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

#include <cstdint>
#include <memory>
#include <vector>

#include "core/distributed_runtime/distributed_worker_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/distributed_runtime/worker_step_dispatch.h"
#include "core/framework/batch/batch_group.h"
#include "core/framework/batch/forward_input_factory.h"
#include "core/framework/eplb/eplb_controller.h"
#include "core/framework/tokenizer/tokenizer_args.h"
#include "core/runtime/forward_params.h"

namespace xllm {

class KVTransferCoordinatorBase;
class ModelResidencyCoordinator;

class LLMEngine final : public Engine {
 public:
  LLMEngine(const runtime::Options& options,
            DistributedWorkerManager& distributed_worker_manager);

  bool init(MasterStatus master_status,
            ModelResidencyCoordinator* residency,
            std::shared_ptr<KVTransferCoordinatorBase> transfer_coordinator);

  ForwardOutput step(BatchGroup& batch);
  std::vector<RawForwardOutput> collect_step_outputs(const BatchGroup& batch);
  const TokenizerArgs& tokenizer_args() const { return tokenizer_args_; }

 private:
  std::vector<RawForwardOutput> take_batch_outputs(
      const BatchGroup& batch,
      WorkerStepResults& results) const;
  void attach_embedding_output_metadata(const Batch& batch,
                                        RawForwardOutput& output) const;

  runtime::Options options_;
  TokenizerArgs tokenizer_args_;
  DistributedWorkerManager& distributed_worker_manager_;
  uint32_t dp_local_size_;
  std::unique_ptr<EplbController> eplb_controller_;
  std::unique_ptr<ForwardInputFactory> forward_input_factory_;
};

}  // namespace xllm

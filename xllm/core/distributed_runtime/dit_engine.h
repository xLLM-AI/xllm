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
#include <string>
#include <vector>

#include "core/distributed_runtime/distributed_worker_manager.h"
#include "engine.h"
#include "framework/batch/dit_batch.h"

namespace xllm {

class DiTEngine : public Engine {
 public:
  explicit DiTEngine(const runtime::Options& options);

  DiTForwardOutput step(std::vector<DiTBatch>& batch);
  using EncodingGroup = std::vector<std::shared_ptr<DiTRequest>>;
  void prepare_conditioning(const std::vector<EncodingGroup>& groups);
  int32_t encoder_replicas() const { return encoder_replicas_; }
  void release_conditioning(int32_t encoder_root_rank,
                            std::vector<std::string> request_ids);

  const runtime::Options& options() const { return options_; }

  bool init();

  std::shared_ptr<DistributedWorkerManager> get_distributed_worker_manager()
      const {
    return distributed_worker_manager_;
  }

 private:
  folly::SemiFuture<DiTForwardOutput> execute(const DiTForwardInput& input,
                                              int32_t first_rank);

  std::shared_ptr<DistributedWorkerManager> distributed_worker_manager_;
  runtime::Options options_;
  int32_t encoder_replicas_ = 1;
  int32_t workers_per_encoder_group_ = 0;
};

}  // namespace xllm

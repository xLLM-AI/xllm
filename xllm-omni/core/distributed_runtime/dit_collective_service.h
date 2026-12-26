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

#pragma once

#include <functional>
#include <mutex>
#include <unordered_map>

#include "xllm/core/distributed_runtime/collective_service.h"

namespace xllm_omni {

class DiTCollectiveService final : public xllm::CollectiveService {
 public:
  using xllm::CollectiveService::CollectiveService;

  using CheckpointHandler = std::function<bool(int32_t)>;
  uint64_t track_forward(CheckpointHandler handler);
  void finish_forward(uint64_t id);
  void Checkpoint(google::protobuf::RpcController*,
                  const xllm::proto::DiTCheckpoint* request,
                  xllm::proto::DiTDecision* response,
                  google::protobuf::Closure* done) override;

 private:
  std::mutex mutex_;
  uint64_t forward_id_ = 0;
  std::unordered_map<uint64_t, CheckpointHandler> checkpoints_;
};

}  // namespace xllm_omni

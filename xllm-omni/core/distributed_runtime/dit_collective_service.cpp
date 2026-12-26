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

#include "xllm-omni/core/distributed_runtime/dit_collective_service.h"

#include <brpc/closure_guard.h>

#include <utility>

namespace xllm_omni {

// Disjoint encoder groups can have concurrent forwards.
uint64_t DiTCollectiveService::track_forward(CheckpointHandler handler) {
  std::lock_guard lock(mutex_);
  checkpoints_.emplace(++forward_id_, std::move(handler));
  return forward_id_;
}

void DiTCollectiveService::finish_forward(uint64_t id) {
  std::lock_guard lock(mutex_);
  checkpoints_.erase(id);
}

void DiTCollectiveService::Checkpoint(google::protobuf::RpcController*,
                                      const xllm::proto::DiTCheckpoint* request,
                                      xllm::proto::DiTDecision* response,
                                      google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  std::lock_guard lock(mutex_);
  auto it = checkpoints_.find(request->control_id());
  if (it != checkpoints_.end()) {
    response->set_cancelled(it->second(request->progress()));
  }
}

}  // namespace xllm_omni

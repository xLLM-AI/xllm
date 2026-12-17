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

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "core/common/macros.h"
#include "worker.pb.h"

namespace xllm {

class CollectiveService final : public proto::Collective {
 public:
  explicit CollectiveService(int32_t total_num);
  ~CollectiveService() override = default;

  using CheckpointHandler = std::function<bool(int32_t)>;
  uint64_t track_forward(CheckpointHandler handler);
  void finish_forward(uint64_t id);
  void Checkpoint(google::protobuf::RpcController*,
                  const proto::DiTCheckpoint* request,
                  proto::DiTDecision* response,
                  google::protobuf::Closure* done) override;

  void Sync(::google::protobuf::RpcController* controller,
            const proto::AddressInfo* request,
            proto::CommUniqueIdList* response,
            ::google::protobuf::Closure* done) override;

  // Wait for every worker to register and return a consistent address snapshot.
  std::unordered_map<int32_t, std::string> wait();
  bool workers_share_ipc_namespace();
  // A timed-out rendezvous must not expose a partial worker set.
  std::optional<std::unordered_map<int32_t, std::string>> wait_until(
      std::chrono::steady_clock::time_point deadline);

 private:
  DISALLOW_COPY_AND_ASSIGN(CollectiveService);

  int32_t total_num_ = 0;
  std::mutex mutex_;
  uint64_t forward_id_ = 0;
  std::unordered_map<uint64_t, CheckpointHandler> checkpoints_;
  std::condition_variable registration_cv_;
  std::unordered_map<int32_t, std::string> addrs_map_;
  std::unordered_map<int32_t, std::string> ipc_namespaces_;
};

}  // namespace xllm

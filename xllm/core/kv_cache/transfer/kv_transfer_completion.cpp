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

#include "core/kv_cache/transfer/kv_transfer_completion.h"

#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <utility>

#include "core/framework/parallel_state/process_group.h"
#include "core/platform/device.h"

namespace xllm {
namespace {

constexpr std::chrono::seconds kKVTransferWaitTimeout{60};

}  // namespace

KVTransferCompletion::KVTransferCompletion(
    folly::SemiFuture<std::vector<std::string>> future)
    : future_(std::move(future).via(&folly::InlineExecutor::instance())) {}

KVTransferCompletion::~KVTransferCompletion() {
  CHECK(!future_.valid())
      << "pending KV transfers must finish before source blocks are released";
}

void KVTransferCompletion::wait(const std::array<ProcessGroup*, 2>& groups,
                                const Device& device) {
  if (!future_.valid()) {
    return;
  }
  auto future = std::move(future_);
  // Timed SemiFuture waits detach deferred callbacks; retain an eager future.
  CHECK(future.wait(kKVTransferWaitTimeout).isReady())
      << "P/D PUSH completion timed out";
  auto result = std::move(future).getTry();
  CHECK(result.hasValue()) << "Unconfirmed P/D PUSH write: "
                           << result.exception().what();
  CHECK(result.value().empty())
      << "P/D PUSH write failed for " << result.value().front();
  // Only the output driver returns the sampled token. It must also observe
  // completion from every TP/CP writer before it may return that token.
  torch::Tensor ready;
  ProcessGroup* previous = nullptr;
  for (auto* group : groups) {
    if (!group || group->world_size() <= 1 || group == previous) {
      continue;
    }
    if (!ready.defined()) {
      ready = torch::ones(
          {1},
          torch::TensorOptions().dtype(torch::kInt32).device(device.unwrap()));
    }
    group->allreduce(ready);
    previous = group;
  }
  if (ready.defined()) {
    (void)ready.to(torch::kCPU);
  }
}

class KVTransferTracker::State final {
 public:
  void start() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++pending_transfers_;
  }

  void finish() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      --pending_transfers_;
    }
    completion_cv_.notify_all();
  }

  bool has_pending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_transfers_ > 0;
  }

  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    completion_cv_.wait(lock, [this]() { return pending_transfers_ == 0; });
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable completion_cv_;
  size_t pending_transfers_ = 0;
};

KVTransferTracker::Completion::Completion(std::shared_ptr<State> state)
    : state_(std::move(state)) {
  state_->start();
}

KVTransferTracker::Completion::~Completion() { state_->finish(); }

KVTransferTracker::KVTransferTracker() : state_(std::make_shared<State>()) {}

KVTransferTracker::~KVTransferTracker() { wait(); }

std::shared_ptr<KVTransferTracker::Completion> KVTransferTracker::track() {
  return std::shared_ptr<Completion>(new Completion(state_));
}

bool KVTransferTracker::has_pending() const { return state_->has_pending(); }

void KVTransferTracker::wait() { state_->wait(); }

}  // namespace xllm

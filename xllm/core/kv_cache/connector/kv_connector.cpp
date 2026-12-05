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

#include "core/kv_cache/connector/kv_connector.h"

#include <glog/logging.h>

namespace xllm {

void KVConnector::PrefixMatch::mount(Sequence& sequence) && {
  if (auto mount = std::move(mount_)) {
    mount(sequence);
  }
}

KVConnector::PrefixMatch KVConnector::lookup_prefix(Sequence&, size_t) {
  return {};
}

KVConnector::Allocation KVConnector::allocate_cache(AllocationOption&) {
  return folly::makeUnexpected(NoAllocation::UNSUPPORTED);
}

KVConnector::TransferPlan::TransferPlan(KVConnector& owner,
                                        uint32_t rank,
                                        std::optional<uint64_t> batch)
    : transfer_id([] {
        static std::atomic<uint64_t> next{1};
        return next.fetch_add(1, std::memory_order_relaxed);
      }()),
      dp_rank(rank),
      batch_id(batch),
      owner_(owner) {}

Status KVConnector::submit(Plan plan, OnDone on_done) {
  CHECK(plan);
  if (&plan->owner_ != this || plan->submitted_.test_and_set()) {
    return {StatusCode::INVALID_ARGUMENT,
            "KV plan has a different owner or was already submitted"};
  }
  struct Pending {
    Completed completion;
    std::shared_ptr<KVTransferTracker::Completion> active;
  };
  auto pending = std::make_shared<Pending>(
      Pending{{plan, std::move(on_done), {}}, transfers_.track()});
  plan->dispatch([this, pending](Result result) {
    CompletionCallback wake;
    std::shared_ptr<KVTransferTracker::Completion> active;
    {
      std::lock_guard lock(mutex_);
      CHECK(pending->completion.plan) << "Duplicate KV transfer completion";
      pending->completion.result = result;
      completed_.emplace_back(std::move(pending->completion));
      active = std::move(pending->active);
      wake = wake_;
    }
    if (wake) {
      wake();
    }
  });
  return {};
}

void KVConnector::set_completion_callback(CompletionCallback callback) {
  {
    std::lock_guard lock(mutex_);
    wake_ = callback;
    if (completed_.empty()) {
      return;
    }
  }
  if (callback) {
    callback();
  }
}

void KVConnector::drain_completions() {
  std::deque<Completed> completed;
  {
    std::lock_guard lock(mutex_);
    completed.swap(completed_);
  }
  for (auto& transfer : completed) {
    transfer.plan->finish(transfer.result);
    if (transfer.deliver) {
      transfer.deliver(transfer.result);
    }
  }
}

bool KVConnector::has_submitted_transfers() const {
  std::lock_guard lock(mutex_);
  return !completed_.empty() || transfers_.has_pending();
}

void KVConnector::wait_for_transfers() {
  transfers_.wait();
  drain_completions();
}

}  // namespace xllm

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

#include <folly/Function.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include "core/common/scheduler_task_queue.h"
#include "core/common/types.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"

namespace xllm {

class KVConnector {
 public:
  virtual ~KVConnector() = default;

  enum class Outcome { SUCCEEDED, INCOMPLETE, CANCELLED, FAILED };
  struct Result {
    Outcome outcome;
    size_t completed_units;
  };
  using Done = std::function<void(Result)>;
  using OnDone = folly::Function<void(const Result&)>;
  class TransferPlan {
   public:
    virtual ~TransferPlan() = default;
    const uint64_t transfer_id;
    const uint32_t dp_rank;
    const std::optional<uint64_t> batch_id;

   protected:
    TransferPlan(KVConnector& owner,
                 uint32_t rank,
                 std::optional<uint64_t> batch);

   private:
    friend class KVConnector;
    virtual void dispatch(Done done) const = 0;
    virtual void finish(const Result& result) const = 0;
    KVConnector& owner_;
    mutable std::atomic_flag submitted_ = ATOMIC_FLAG_INIT;
  };
  using Plan = std::shared_ptr<const TransferPlan>;

 protected:
  Status submit(Plan plan, OnDone on_done = {});

  explicit KVConnector(SchedulerTaskQueue& scheduler_tasks)
      : scheduler_tasks_(scheduler_tasks) {}
  void wait_for_transfers();

  SchedulerTaskQueue& scheduler_tasks_;

 private:
  KVTransferTracker transfers_;
};

}  // namespace xllm

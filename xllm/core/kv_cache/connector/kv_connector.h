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

#include <folly/Expected.h>
#include <folly/Function.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "core/common/types.h"
#include "core/kv_cache/transfer/kv_transfer_completion.h"

namespace xllm {

class Sequence;

class KVConnector {
 public:
  using CompletionCallback = std::function<void()>;
  virtual ~KVConnector() = default;

  class PrefixMatch final {
   public:
    PrefixMatch() = default;
    PrefixMatch(size_t tokens, folly::Function<void(Sequence&)> mount)
        : tokens_(tokens), mount_(std::move(mount)) {}
    size_t tokens() const { return tokens_; }
    void mount(Sequence& sequence) &&;

   private:
    size_t tokens_ = 0;
    folly::Function<void(Sequence&)> mount_;
  };
  virtual PrefixMatch lookup_prefix(Sequence& sequence, size_t hbm_tokens);

  class AllocationOption {
   public:
    virtual ~AllocationOption() = default;
  };
  enum class NoAllocation {
    ALREADY_CACHED,
    NO_WRITABLE_RANGE,
    NO_CAPACITY,
    UNSUPPORTED
  };
  class Reservation {
   public:
    virtual ~Reservation() = default;
  };
  using Allocation =
      folly::Expected<std::unique_ptr<Reservation>, NoAllocation>;
  virtual Allocation allocate_cache(AllocationOption& option);

  class TransferOption {
   public:
    virtual ~TransferOption() = default;
  };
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
  using BuildResult = folly::Expected<Plan, Status>;
  virtual BuildResult build_transfer_plan(TransferOption&& option) = 0;
  Status submit(Plan plan, OnDone on_done = {});
  void set_completion_callback(CompletionCallback callback);
  void drain_completions();
  bool has_submitted_transfers() const;

 protected:
  void wait_for_transfers();
  void enqueue_completion(folly::Function<void()> completion);

 private:
  mutable std::mutex mutex_;
  CompletionCallback wake_;
  std::deque<folly::Function<void()>> completed_;
  KVTransferTracker transfers_;
};

}  // namespace xllm

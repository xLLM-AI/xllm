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

#include <absl/time/time.h>
#include <folly/futures/Future.h>

#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/common/macros.h"
#include "core/common/types.h"
#include "core/distributed_runtime/dit_engine.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/batch/dit_batch.h"
#include "core/framework/batch/dit_batch_factory.h"
#include "core/framework/request/dit_request.h"
#include "core/scheduler/scheduler.h"
#include "core/scheduler/scheduler_notifier.h"
#include "core/util/threadpool.h"

namespace xllm {

class DiTAsyncResponseProcessor final {
 public:
  DiTAsyncResponseProcessor(int32_t num_response_handling_threads,
                            bool disable_log_stats);
  ~DiTAsyncResponseProcessor();

  void process_completed_request(std::shared_ptr<DiTRequest> request);
  void process_failed_request(std::shared_ptr<DiTRequest> request,
                              Status status);

  // Wait for all previously scheduled response tasks to complete.
  void wait_completion();

 private:
  DISALLOW_COPY_AND_ASSIGN(DiTAsyncResponseProcessor);

  // The thread pool handles output generation and the corresponding callback
  // in one task. Different requests can run concurrently, while each request
  // keeps generate_output() -> output_func() ordering.
  ThreadPool response_threadpool_;

  bool disable_log_stats_ = false;
};

class DiTScheduler : public SchedulerBase {
 public:
  struct Options {
    // the request per batch
    PROPERTY(int32_t, max_request_per_batch) = 4;
    PROPERTY(int32_t, num_response_handling_threads) = 4;
    PROPERTY(bool, disable_log_stats) = false;
  };

  ~DiTScheduler() override = default;

  // add a new request to scheduler.
  bool add_request(std::shared_ptr<DiTRequest>& request) {
    return add_requests({&request, 1});
  }
  virtual bool add_requests(
      std::span<const std::shared_ptr<DiTRequest>> requests) = 0;
  virtual void cancel_queued() = 0;
};

class DiTDynamicBatchScheduler : public DiTScheduler {
 public:
  DiTDynamicBatchScheduler(DiTEngine* engine, const Options& options);
  ~DiTDynamicBatchScheduler() override;

  bool add_requests(
      std::span<const std::shared_ptr<DiTRequest>> requests) override;
  void cancel_queued() override;

  void step(const absl::Duration& timeout) override;

  void generate() override;

  // inc/dec pending requests
  void incr_pending_requests(size_t count) override {
    pending_requests_.fetch_add(count, std::memory_order_relaxed);
  }

  void decr_pending_requests() override {
    const auto old_value =
        pending_requests_.fetch_sub(1, std::memory_order_relaxed);
    CHECK_GT(old_value, 0) << "pending requests underflow";
  }

  size_t num_pending_requests() override {
    return pending_requests_.load(std::memory_order_relaxed);
  }

  std::vector<std::shared_ptr<DiTRequest>> get_running_requests() {
    return running_requests_;
  }

 protected:
  const Options options_;

  // the engine to run the batch
  DiTEngine* engine_;
  DiTBatchFactory batch_factory_;

  // a thread safe queue of requests, bounded by kRequestQueueSize
  // the schedule owns the requests and manages their lifetimes.
  std::mutex queue_mutex_;
  std::deque<std::shared_ptr<DiTRequest>> request_queue_;
  size_t reserved_slots_ = 0;
  std::shared_ptr<SchedulerNotifier> notifier_;

  // a batch of requests in running state
  std::vector<std::shared_ptr<DiTRequest>> running_requests_;

  // Only the scheduler thread may issue worker commands.
  std::unordered_map<int32_t, std::vector<std::string>> releases_;

  // response handler
  std::unique_ptr<DiTAsyncResponseProcessor> response_handler_;

  // the number of requests that are waiting to be scheduled
  std::atomic<size_t> pending_requests_{0};

  // Build a batch in FIFO order.
  virtual std::vector<DiTBatch> prepare_batch();

 private:
  std::vector<DiTBatch> schedule_request(const absl::Duration& timeout);

  // process the batch output
  void process_batch_output();

  // Cancel queued and running requests and notify their callbacks.
  void abort_all_requests();
};

}  // namespace xllm

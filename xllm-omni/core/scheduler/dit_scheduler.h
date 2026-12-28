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

#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "xllm-omni/core/distributed_runtime/dit_engine.h"
#include "xllm-omni/core/framework/batch/dit_batch.h"
#include "xllm-omni/core/framework/request/dit_request.h"
#include "xllm/core/common/macros.h"
#include "xllm/core/common/types.h"
#include "xllm/core/scheduler/scheduler_notifier.h"
#include "xllm/core/util/threadpool.h"

namespace xllm_omni {

class DiTAsyncResponseProcessor final {
 public:
  DiTAsyncResponseProcessor(int32_t num_response_handling_threads,
                            bool disable_log_stats);
  ~DiTAsyncResponseProcessor();

  void process_completed_request(std::shared_ptr<DiTRequest> request,
                                 double engine_step_latency_ms);
  void process_failed_request(std::shared_ptr<DiTRequest> request,
                              xllm::Status status);

  // Wait for all previously scheduled response tasks to complete.
  void wait_completion();

 private:
  DISALLOW_COPY_AND_ASSIGN(DiTAsyncResponseProcessor);

  // The thread pool handles output generation and the corresponding callback
  // in one task. Different requests can run concurrently, while each request
  // keeps generate_output() -> output_func() ordering.
  xllm::ThreadPool response_threadpool_;

  bool disable_log_stats_ = false;
};

class DiTScheduler final {
 public:
  struct Options {
    // the request per batch
    PROPERTY(int32_t, max_request_per_batch) = 4;
    PROPERTY(int32_t, num_response_handling_threads) = 4;
    PROPERTY(bool, disable_log_stats) = false;
  };

  DiTScheduler(DiTEngine* engine, const Options& options);
  ~DiTScheduler();

  bool add_requests(std::span<const std::shared_ptr<DiTRequest>> requests);
  void remove_cancelled_requests();

  void step(const absl::Duration& timeout);

  // inc/dec pending requests
  void incr_pending_requests(size_t count) {
    pending_requests_.fetch_add(count, std::memory_order_relaxed);
  }

  void decr_pending_requests() {
    const auto old_value =
        pending_requests_.fetch_sub(1, std::memory_order_relaxed);
    CHECK_GT(old_value, 0) << "pending requests underflow";
  }

 private:
  const Options options_;

  // the engine to run the batch
  DiTEngine* engine_;

  // a thread safe queue of requests, bounded by kRequestQueueSize
  // the schedule owns the requests and manages their lifetimes.
  std::mutex queue_mutex_;
  std::deque<std::shared_ptr<DiTRequest>> request_queue_;
  size_t reserved_slots_ = 0;
  std::shared_ptr<xllm::SchedulerNotifier> notifier_;

  // a batch of requests in running state
  DiTBatch running_batch_;

  // Only the scheduler thread may issue worker commands.
  std::unordered_map<int32_t, std::vector<std::string>> releases_;

  // response handler
  std::unique_ptr<DiTAsyncResponseProcessor> response_handler_;

  // the number of requests that are waiting to be scheduled
  std::atomic<size_t> pending_requests_{0};

  // Build a batch in FIFO order.
  void prepare_batch();

  // process the batch output
  void process_batch_output(double engine_step_latency_ms);

  // Cancel queued and running requests and notify their callbacks.
  void abort_all_requests();
};

}  // namespace xllm_omni

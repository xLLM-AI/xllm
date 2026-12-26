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

#include "xllm-omni/core/scheduler/dit_scheduler.h"

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "xllm/core/framework/config/service_config.h"
#include "xllm/core/util/scope_guard.h"

namespace xllm_omni {
namespace {

class ResponseGate final {
 public:
  void wait_until_released() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++entered_;
    condition_.notify_all();
    condition_.wait(lock, [this]() { return released_; });
  }

  bool wait_for_entries(size_t count = 1) {
    std::unique_lock<std::mutex> lock(mutex_);
    return condition_.wait_for(lock, std::chrono::seconds(10), [this, count]() {
      return entered_ >= count;
    });
  }

  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    condition_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  size_t entered_ = 0;
  bool released_ = false;
};

TEST(DiTAsyncResponseProcessorTest, CancelledVideoReturnsErrorToWaitingCaller) {
  int responses = 0;
  DiTRequestState state(
      DiTInputParams{},
      DiTGenerationParams{},
      [&responses](const DiTRequestOutput& output) {
        ++responses;
        EXPECT_TRUE(output.cancelled);
        EXPECT_TRUE(output.outputs.empty());
        EXPECT_TRUE(output.status.has_value());
        if (output.status) {
          EXPECT_EQ(output.status->code(), xllm::StatusCode::CANCELLED);
        }
        return true;
      },
      DiTRequestKind::kVideo);
  auto request =
      std::make_shared<DiTRequest>("video", "", "", std::move(state));
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/1,
                                      /*disable_log_stats=*/true);
  ResponseGate gate;
  DiTRequestState blocker(
      DiTInputParams{},
      DiTGenerationParams{},
      [&gate](const DiTRequestOutput&) {
        gate.wait_until_released();
        return true;
      },
      DiTRequestKind::kImage);
  processor.process_failed_request(
      std::make_shared<DiTRequest>("blocker", "", "", std::move(blocker)),
      xllm::Status(xllm::StatusCode::INVALID_ARGUMENT, "invalid request"));
  EXPECT_TRUE(gate.wait_for_entries());
  processor.process_completed_request(request, /*engine_step_latency_ms=*/0);
  request->set_cancel();
  gate.release();
  processor.wait_completion();
  EXPECT_EQ(responses, 1);
}

TEST(DiTAsyncResponseProcessorTest, CancelledCandidatesEachCompleteOnce) {
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/1,
                                      /*disable_log_stats=*/true);
  std::vector<int32_t> responses(2);
  for (size_t i = 0; i < responses.size(); ++i) {
    DiTRequestState state(
        DiTInputParams{},
        DiTGenerationParams{},
        [&responses, i](const DiTRequestOutput& output) {
          EXPECT_TRUE(output.cancelled);
          EXPECT_EQ(output.request_id, std::to_string(i));
          EXPECT_TRUE(output.outputs.empty());
          ++responses[i];
          return true;
        },
        DiTRequestKind::kVideo);
    state.control = std::make_shared<DiTRequestControl>();
    state.control->cancelled.store(true);
    processor.process_completed_request(
        std::make_shared<DiTRequest>(
            std::to_string(i), "", "", std::move(state)),
        /*engine_step_latency_ms=*/0);
  }
  processor.wait_completion();
  EXPECT_EQ(responses, (std::vector<int32_t>{1, 1}));
}

TEST(DiTAsyncResponseProcessorTest, ResponseWorkersUseExplicitThreadCount) {
  auto& config = xllm::ServiceConfig::get_instance();
  const auto saved = config.num_response_handling_threads();
  xllm::ScopeGuard restore(
      [&] { config.num_response_handling_threads(saved); });
  config.num_response_handling_threads(1);
  auto gate = std::make_shared<ResponseGate>();
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/2,
                                      /*disable_log_stats=*/true);
  for (int32_t i = 0; i < 2; ++i) {
    DiTRequestState state(
        DiTInputParams{},
        DiTGenerationParams{},
        [gate](const DiTRequestOutput& /*output*/) {
          gate->wait_until_released();
          return true;
        },
        DiTRequestKind::kImage);
    auto request = std::make_shared<DiTRequest>(std::to_string(i),
                                                /*x_request_id=*/"",
                                                /*x_request_time=*/"",
                                                std::move(state));
    processor.process_failed_request(
        std::move(request),
        xllm::Status(xllm::StatusCode::INVALID_ARGUMENT, "invalid request"));
  }

  const bool all_responses_started = gate->wait_for_entries(/*count=*/2);
  gate->release();
  processor.wait_completion();
  EXPECT_TRUE(all_responses_started);
}

}  // namespace
}  // namespace xllm_omni

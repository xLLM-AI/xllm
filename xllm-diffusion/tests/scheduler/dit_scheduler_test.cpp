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

#include "xllm-diffusion/scheduler/dit_scheduler.h"

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <semaphore>
#include <string>
#include <utility>

#include "core/framework/config/service_config.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

TEST(DiTAsyncResponseProcessorTest, ResponseWorkersUseExplicitThreadCount) {
  auto& threads = ServiceConfig::get_instance().num_response_handling_threads();
  const auto previous = std::exchange(threads, 1);
  ScopeGuard restore([&threads, previous] { threads = previous; });

  std::counting_semaphore<2> started(0);
  std::counting_semaphore<2> finish(0);
  DiTAsyncResponseProcessor processor(/*num_response_handling_threads=*/2,
                                      /*disable_log_stats=*/true);
  for (int i = 0; i < 2; ++i) {
    DiTRequestState state(
        DiTInputParams{},
        DiTGenerationParams{},
        [&](const DiTRequestOutput&) {
          started.release();
          finish.acquire();
          return true;
        },
        DiTRequestKind::kImage);
    auto request = std::make_shared<DiTRequest>(std::to_string(i),
                                                /*x_request_id=*/"",
                                                /*x_request_time=*/"",
                                                std::move(state));
    processor.process_failed_request(
        std::move(request),
        Status(StatusCode::INVALID_ARGUMENT, "invalid request"));
  }

  // Both callbacks must enter before either can leave the worker pool.
  EXPECT_TRUE(started.try_acquire_for(std::chrono::seconds(5)));
  EXPECT_TRUE(started.try_acquire_for(std::chrono::seconds(5)));
  finish.release(2);
  processor.wait_completion();
}

}  // namespace
}  // namespace xllm

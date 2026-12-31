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

#include <folly/Function.h>

#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "xllm-omni/core/distributed_runtime/dit_engine.h"
#include "xllm-omni/core/framework/model_policy/dit_request_policy.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm-omni/core/scheduler/dit_scheduler.h"
#include "xllm/api_service/call.h"
#include "xllm/core/distributed_runtime/master.h"

namespace xllm_omni {

class DiTMaster final : public xllm::Master {
 public:
  explicit DiTMaster(const xllm::Options& options);
  ~DiTMaster() override;
  void remove_cancelled_requests() { scheduler_->remove_cancelled_requests(); }
  const VideoRequestPolicy& video_request_policy() const {
    return request_policy_.video_request_policy.value();
  }
  const DiTGenerationParams& image_defaults() const {
    return request_policy_.image_defaults;
  }

  const xllm::ModelArgs* model_args() const override { return nullptr; }

  // handle a request, the engine will execute the request asynchronously
  void handle_request(DiTRequestParams params,
                      std::optional<xllm::Call*> call,
                      DiTOutputCallback callback);

  // batch generation
  void handle_batch_request(std::vector<DiTRequestParams> params_vec,
                            BatchDiTOutputCallback callback);

  // start running loop
  void run() override;

 private:
  void schedule_requests(std::vector<DiTRequestParams> params,
                         std::optional<xllm::Call*> call,
                         BatchDiTOutputCallback callback);
  DiTRequestPolicy request_policy_;
  std::unique_ptr<DiTEngine> dit_engine_;
  // Scheduler must be destroyed before the engine it references.
  std::unique_ptr<DiTScheduler> scheduler_;

  // thread pool for handling requests
  std::unique_ptr<xllm::ThreadPool> threadpool_;

  // thread for moving forward the scheduler
  std::thread loop_thread_;

  // flag to stop the loop
  std::atomic_bool stopped_{false};

  // flag to indicate if the handler is running
  std::atomic_bool running_{false};
};

}  // namespace xllm_omni

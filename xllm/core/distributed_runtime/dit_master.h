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

#include "dit_engine.h"
#include "framework/request/dit_request_params.h"
#include "master.h"
#include "models/dit/dit_model_policy.h"
#include "scheduler/dit_scheduler.h"

namespace xllm {

class Call;

class DiTMaster : public Master {
 public:
  explicit DiTMaster(const Options& options);
  ~DiTMaster();
  void remove_cancelled_requests() { scheduler_->remove_cancelled_requests(); }
  const VideoRequestPolicy& video_request_policy() const {
    return request_policy_.video_request_policy.value();
  }
  const DiTGenerationParams& image_defaults() const {
    return request_policy_.image_defaults;
  }

  const ModelArgs* model_args() const override {
    return dit_engine_ != nullptr ? &dit_engine_->model_args() : nullptr;
  }

  // handle a request, the engine will execute the request asynchronously
  void handle_request(DiTRequestParams params,
                      std::optional<Call*> call,
                      DiTOutputCallback callback);

  // batch generation
  void handle_batch_request(std::vector<DiTRequestParams> params_vec,
                            BatchDiTOutputCallback callback);

  // start running loop
  void run() override;

  // generate will run all request done at once,
  // this is a blocking call
  void generate();

 private:
  void schedule_requests(std::vector<DiTRequestParams> params,
                         std::optional<Call*> call,
                         BatchDiTOutputCallback callback);
  DiTRequestPolicy request_policy_;
  std::unique_ptr<DiTEngine> dit_engine_;
  // Scheduler must be destroyed before the engine it references.
  std::unique_ptr<DiTScheduler> scheduler_;

  // thread pool for handling requests
  std::unique_ptr<ThreadPool> threadpool_;

  // thread for moving forward the scheduler
  std::thread loop_thread_;

  // flag to stop the loop
  std::atomic_bool stoped_{false};

  // flag to indicate if the handler is running
  std::atomic_bool running_{false};
};

}  // namespace xllm

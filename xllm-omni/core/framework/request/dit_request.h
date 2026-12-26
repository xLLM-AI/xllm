/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "xllm-omni/core/framework/request/dit_request_output.h"
#include "xllm-omni/core/framework/request/dit_request_state.h"
#include "xllm-omni/core/runtime/dit_forward_params.h"
#include "xllm/core/framework/request/request_base.h"
#include "xllm/proto/common.pb.h"

namespace xllm_omni {

class DiTRequest final : public xllm::RequestBase {
 public:
  DiTRequest(const std::string& request_id,
             const std::string& x_request_id,
             const std::string& x_request_time,
             DiTRequestState state,
             const std::string& service_request_id = "",
             const std::string& source_xservice_addr = "",
             xllm::RateLimiter* rate_limiter = nullptr);

  bool finished() const;

  void handle_forward_output(torch::Tensor output,
                             torch::Tensor audio_output = torch::Tensor());

  const DiTRequestOutput generate_output();

  void log_statistic(double total_latency);

  // Mark the request as cancelled (e.g. client disconnected).
  void set_cancel() { cancelled_.store(true, std::memory_order_relaxed); }

  // Whether the request has been cancelled.
  bool cancelled() const {
    return cancelled_.load(std::memory_order_relaxed) ||
           (state_.control && state_.control->cancelled.load());
  }

  // Returns true only when the response connection has closed.
  bool cancel_if_disconnected();

  DiTRequestState& state() { return state_; }

 private:
  std::vector<DiTGenerationOutput> generate_image_outputs() const;
  std::vector<DiTGenerationOutput> generate_video_outputs() const;

  DiTRequestState state_;
  DiTForwardOutput output_;
  std::atomic<bool> cancelled_{false};
};

}  // namespace xllm_omni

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

#include <torch/types.h>

#include <atomic>
#include <string>
#include <utility>
#include <vector>

#include "xllm-omni/core/framework/model/dit_model_output.h"
#include "xllm-omni/core/framework/request/dit_request_output.h"
#include "xllm-omni/core/framework/request/dit_request_state.h"
#include "xllm/core/common/rate_limiter.h"
#include "xllm/core/util/timer.h"

namespace xllm_omni {

// Adopts the slot already acquired at the service entry. Validation can
// release it locally or transfer it to the request that owns the RPC.
class DiTRequestSlot final {
 public:
  DiTRequestSlot() = default;
  explicit DiTRequestSlot(xllm::RateLimiter& limiter) : limiter_(&limiter) {}
  DiTRequestSlot(DiTRequestSlot&& other) noexcept
      : limiter_(std::exchange(other.limiter_, nullptr)) {}
  ~DiTRequestSlot() {
    if (limiter_ != nullptr) {
      limiter_->decrease_one_request();
    }
  }

 private:
  xllm::RateLimiter* limiter_ = nullptr;
};

class DiTRequest final {
 public:
  DiTRequest(std::string request_id,
             std::string x_request_id,
             std::string x_request_time,
             DiTRequestState state,
             DiTRequestSlot slot = {});

  const std::string& request_id() const { return request_id_; }
  double elapsed_seconds() const { return timer_.elapsed_seconds(); }

  bool finished() const;

  void handle_forward_output(torch::Tensor output,
                             torch::Tensor audio_output = torch::Tensor());

  DiTRequestOutput generate_output() const;

  void log_statistic(double total_latency) const;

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

  xllm::Timer timer_;
  std::string request_id_;
  std::string x_request_id_;
  std::string x_request_time_;
  // Destroy the response callback in state_ before returning the slot.
  DiTRequestSlot slot_;
  DiTRequestState state_;
  DiTForwardOutput output_;
  std::atomic<bool> cancelled_{false};
};

}  // namespace xllm_omni

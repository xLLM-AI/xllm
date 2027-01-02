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

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

#include "core/common/types.h"

namespace xllm {

// Residency RPCs can outlive a caller timeout. Serialize their work and
// remember successful transitions so retrying an unknown result cannot reload
// weights.
class WorkerResidencyState final {
 public:
  template <typename Operation>
  bool initialize(MasterStatus status, Operation&& operation) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status != MasterStatus::WAKEUP && !status.is_sleep()) {
      return false;
    }
    if (!std::forward<Operation>(operation)()) {
      return false;
    }
    status_ = status;
    transition_id_ = 0;
    last_wakeup_.reset();
    return true;
  }

  template <typename Operation>
  bool sleep(MasterStatus status,
             uint64_t transition_id,
             Operation&& operation) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!status_.has_value() || !status.is_sleep()) {
      return false;
    }
    if (transition_id < transition_id_) {
      return false;
    }
    if (transition_id == transition_id_) {
      // A completed sleep remains acknowledged after its matching wakeup.
      // Otherwise a late retry could put an already awake worker to sleep.
      return *status_ == status;
    }
    if (!last_wakeup_ && *status_ != MasterStatus::WAKEUP) {
      return false;
    }
    if (!std::forward<Operation>(operation)()) {
      return false;
    }
    status_ = status;
    transition_id_ = transition_id;
    last_wakeup_.reset();
    return true;
  }

  template <typename Operation>
  bool wakeup(const WakeupOptions& options, Operation&& operation) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (last_wakeup_) {
      return *last_wakeup_ == options;
    }
    if (options.transition_id != transition_id_ ||
        !options.master_status.is_sleep() || status_ != options.master_status ||
        options.remote_addrs.size() != options.src_weight_segments.size()) {
      return false;
    }
    // Copy before loading weights so an allocation failure cannot lose the
    // successful request identity after the device operation has completed.
    WakeupOptions completed_options = options;
    if (!std::forward<Operation>(operation)()) {
      return false;
    }
    last_wakeup_ = std::move(completed_options);
    return true;
  }

 private:
  std::mutex mutex_;
  std::optional<MasterStatus> status_;
  uint64_t transition_id_ = 0;
  std::optional<WakeupOptions> last_wakeup_;
};

}  // namespace xllm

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

#include "core/runtime/worker_residency_state.h"

#include <utility>

namespace xllm {

bool WorkerResidencyState::initialize(MasterStatus status,
                                      absl::FunctionRef<bool()> operation) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status != MasterStatus::WAKEUP && !status.is_sleep()) {
    return false;
  }
  if (!operation()) {
    return false;
  }
  awake_ = status == MasterStatus::WAKEUP;
  transition_id_ = 0;
  sleep_status_ = awake_ ? std::nullopt : std::optional<MasterStatus>(status);
  last_wakeup_.reset();
  return true;
}

bool WorkerResidencyState::sleep(MasterStatus status,
                                 uint64_t transition_id,
                                 absl::FunctionRef<bool()> operation) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!status.is_sleep() || transition_id < transition_id_) {
    return false;
  }
  if (transition_id == transition_id_) {
    // A late retry after wakeup must not put the worker back to sleep.
    return sleep_status_ == status;
  }
  if (!awake_ || !operation()) {
    return false;
  }
  awake_ = false;
  transition_id_ = transition_id;
  sleep_status_ = status;
  last_wakeup_.reset();
  return true;
}

bool WorkerResidencyState::wakeup(const WakeupOptions& options,
                                  absl::FunctionRef<bool()> operation) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (options.transition_id != transition_id_ ||
      sleep_status_ != options.master_status) {
    return false;
  }
  if (last_wakeup_) {
    return last_wakeup_->same_request(options);
  }
  // Copy before loading weights so an allocation failure cannot lose the
  // successful request identity after the device operation has completed.
  WakeupOptions completed_options = options;
  if (!operation()) {
    return false;
  }
  last_wakeup_ = std::move(completed_options);
  awake_ = true;
  return true;
}

}  // namespace xllm

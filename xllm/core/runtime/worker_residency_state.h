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

#include <absl/functional/function_ref.h>

#include <cstdint>
#include <mutex>
#include <optional>

#include "core/common/types.h"

namespace xllm {

// Residency RPCs can outlive a caller timeout. Serialize their work and
// remember successful transitions so retrying an unknown result cannot reload
// weights.
class WorkerResidencyState final {
 public:
  bool initialize(MasterStatus status, absl::FunctionRef<bool()> operation);

  bool sleep(MasterStatus status,
             uint64_t transition_id,
             absl::FunctionRef<bool()> operation);

  bool wakeup(const WakeupOptions& options,
              absl::FunctionRef<bool()> operation);

 private:
  std::mutex mutex_;
  bool awake_ = false;
  uint64_t transition_id_ = 0;
  std::optional<MasterStatus> sleep_status_;
  std::optional<WakeupOptions> last_wakeup_;
};

}  // namespace xllm

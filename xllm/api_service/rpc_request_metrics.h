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

#include <brpc/controller.h>

#include "core/common/metrics.h"
#include "core/util/closure_guard.h"

namespace xllm {

inline void record_request_outcome(const brpc::Controller* ctrl) {
  if (ctrl == nullptr) {
    LOG(ERROR) << "ctrl is nullptr";
    return;
  }

  if (!ctrl->Failed()) {
    COUNTER_INC(server_request_total_ok);
  } else {
    COUNTER_INC(server_request_total_fail);
    if (ctrl->ErrorCode() == brpc::ELIMIT) {
      COUNTER_INC(server_request_total_limit);
    }
  }
}

inline ClosureGuard make_request_guard(
    google::protobuf::RpcController* controller,
    google::protobuf::Closure* done) {
  return ClosureGuard(
      done,
      [](void*) { COUNTER_INC(server_request_in_total); },
      [controller](void*) {
        record_request_outcome(static_cast<brpc::Controller*>(controller));
      });
}

}  // namespace xllm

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

#include <brpc/closure_guard.h>
#include <brpc/controller.h>

#include "core/common/metrics.h"

namespace xllm {

inline void request_out_metric(brpc::Controller* ctrl) {
  if (!ctrl->Failed()) {
    COUNTER_INC(server_request_total_ok);
  } else {
    COUNTER_INC(server_request_total_fail);
    if (ctrl->ErrorCode() == brpc::ELIMIT) {
      COUNTER_INC(server_request_total_limit);
    }
  }
}

class RpcRequestGuard {
 public:
  RpcRequestGuard(google::protobuf::RpcController* controller,
                  google::protobuf::Closure* done)
      : ctrl_(static_cast<brpc::Controller*>(controller)), done_(done) {
    COUNTER_INC(server_request_in_total);
  }

  ~RpcRequestGuard() {
    if (!done_.empty()) {
      request_out_metric(ctrl_);
    }
  }

  brpc::Controller* controller() const { return ctrl_; }

  google::protobuf::Closure* release() {
    request_out_metric(ctrl_);
    return done_.release();
  }

 private:
  brpc::Controller* ctrl_;
  brpc::ClosureGuard done_;
};

}  // namespace xllm

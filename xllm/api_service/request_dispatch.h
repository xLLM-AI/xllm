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

#include <brpc/controller.h>
#include <glog/logging.h>

#include <memory>
#include <string>

#include "api_service/call.h"
#include "api_service/rpc_request_metrics.h"
#include "api_service/stream_call.h"
#include "core/util/closure_guard.h"

namespace xllm {

template <typename CallT, typename Service>
void process_typed_brpc_request(std::unique_ptr<Service>& service_impl,
                                ::google::protobuf::RpcController* controller,
                                const typename CallT::ReqType* request,
                                typename CallT::ResType* response,
                                ::google::protobuf::Closure* done,
                                const char* service_name) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!service_impl) {
    std::string msg =
        std::string(service_name) + " service is not available on this server";
    ctrl->SetFailed(msg);
    LOG(ERROR) << msg;
    return;
  }

  if constexpr (is_stream_call_v<CallT>) {
    if (request->stream()) {
      ctrl->SetFailed("Streaming requests require the HTTP endpoint.");
      return;
    }
  }

  // brpc owns the typed rpc messages and deletes them after done->Run();
  // use_arena=true only suppresses the Call's own delete.
  auto req_pb = const_cast<typename CallT::ReqType*>(request);
  std::shared_ptr<Call> call = std::make_shared<CallT>(
      ctrl, done_guard.release(), req_pb, response, /*use_arena=*/true);
  service_impl->process_async(call);
}

}  // namespace xllm

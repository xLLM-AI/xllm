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
#include <google/protobuf/arena.h>

#include <memory>
#include <string>
#include <utility>

#include "api_service/api_service_impl.h"
#include "api_service/non_stream_call.h"
#include "api_service/request_id.h"
#include "api_service/rpc_request_metrics.h"
#include "api_service/stream_call.h"
#include "xllm_service.pb.h"

namespace xllm::api_service {

template <typename CallT>
void process_typed_brpc_request(APIServiceImpl<CallT>* service,
                                google::protobuf::RpcController* controller,
                                const typename CallT::ReqType* request,
                                typename CallT::ResType* response,
                                google::protobuf::Closure* done,
                                const char* service_name) {
  auto guard = make_request_guard(controller, done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  if (!service) {
    ctrl->SetFailed(std::string(service_name) +
                    " service is not available on this server");
    return;
  }
  if constexpr (is_stream_call_v<CallT>) {
    if (request->stream()) {
      ctrl->SetFailed("Streaming requests require the HTTP endpoint.");
      return;
    }
  }

  // brpc owns both messages until done runs. The call must not delete them.
  auto* input = const_cast<typename CallT::ReqType*>(request);
  service->process_async_impl(std::make_shared<CallT>(
      ctrl, guard.release(), input, response, /*use_arena=*/true));
}

template <typename Request, typename Response, typename ParseRequest>
void process_http_request(
    APIServiceImpl<NonStreamCall<Request, Response>>* service,
    google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    google::protobuf::Closure* done,
    const char* service_name,
    ParseRequest parse_request) {
  auto guard = make_request_guard(controller, done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  ensure_http_x_request_id(ctrl);
  if (!service) {
    ctrl->SetFailed(std::string(service_name) +
                    " service is not available on this server");
    return;
  }

  auto* arena = response->GetArena();
  auto* input = google::protobuf::Arena::CreateMessage<Request>(arena);
  // brpc owns arena allocations. Keep heap messages alive until ownership
  // passes to NonStreamCall, including the parse failure path.
  std::unique_ptr<Request> input_owner(arena ? nullptr : input);
  if (!parse_request(ctrl, input)) {
    return;
  }
  auto* output = google::protobuf::Arena::CreateMessage<Response>(arena);
  std::unique_ptr<Response> output_owner(arena ? nullptr : output);
  auto call = std::make_shared<NonStreamCall<Request, Response>>(
      ctrl,
      guard.release(),
      input,
      output,
      arena != nullptr,
      /*is_http_request=*/true);
  input_owner.release();
  output_owner.release();
  service->process_async_impl(std::move(call));
}

}  // namespace xllm::api_service

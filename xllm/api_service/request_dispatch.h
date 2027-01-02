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
#include <type_traits>

#include "api_service/rpc_request_metrics.h"
#include "api_service/stream_call.h"

namespace xllm {

template <typename Call>
std::shared_ptr<Call> make_http_call(RpcRequestGuard& guard,
                                     typename Call::ReqType* request) {
  auto* arena = request->GetArena();
  std::unique_ptr<typename Call::ReqType> request_owner(arena ? nullptr
                                                              : request);
  auto* response =
      google::protobuf::Arena::CreateMessage<typename Call::ResType>(arena);
  std::unique_ptr<typename Call::ResType> response_owner(arena ? nullptr
                                                               : response);
  auto call = std::make_shared<Call>(guard.controller(),
                                     guard.release(),
                                     request,
                                     response,
                                     arena != nullptr,
                                     /*is_http_request=*/true);
  request_owner.release();
  response_owner.release();
  return call;
}

template <typename CallT, typename Service>
void process_typed_brpc_request(std::unique_ptr<Service>& service_impl,
                                ::google::protobuf::RpcController* controller,
                                const typename CallT::ReqType* request,
                                typename CallT::ResType* response,
                                ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  if (!service_impl) {
    const auto& service_name = ctrl->method()->name();
    std::string msg = service_name + " service is not available on this server";
    ctrl->SetFailed(msg);
    LOG(ERROR) << msg;
    return;
  }

  using Stream = StreamCall<typename CallT::ReqType, typename CallT::ResType>;
  if constexpr (std::is_base_of_v<Stream, CallT>) {
    if (request->stream()) {
      ctrl->SetFailed("Streaming requests require the HTTP endpoint.");
      return;
    }
  }

  // brpc owns the typed rpc messages and deletes them after done->Run();
  // use_arena=true only suppresses the Call's own delete.
  auto req_pb = const_cast<typename CallT::ReqType*>(request);
  service_impl->process_async(std::make_shared<CallT>(
      ctrl, done_guard.release(), req_pb, response, /*use_arena=*/true));
}

}  // namespace xllm

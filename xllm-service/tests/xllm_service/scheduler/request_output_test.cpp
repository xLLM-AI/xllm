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

#include "scheduler/request_output.h"

#include <gtest/gtest.h>

#include <cstdint>

#include "scheduler/response_handler.h"

namespace xllm_service {
namespace {

llm::RequestOutput cancellation() {
  llm::RequestOutput output;
  output.status = llm::Status(llm::StatusCode::CANCELLED, "instance failed");
  return output;
}

TEST(RequestOutputTest, StreamRejectedBeforeAdmissionRetainsHttpStatus) {
  brpc::Controller controller;
  xllm::proto::ChatRequest rpc_request;
  xllm::proto::ChatResponse response;
  Request request;
  request.awaiting_chat_admission = true;
  request.call_data = std::make_shared<ChatCallData>(&controller,
                                                     true,
                                                     brpc::DoNothing(),
                                                     &rpc_request,
                                                     &response,
                                                     nullptr,
                                                     true);
  const std::string body = R"({"error":{"code":429}})";
  EXPECT_TRUE(deliver_chat_admission(request, 429, body));
  EXPECT_FALSE(
      deliver_request_output(request, llm::RequestOutput{}).has_value());
  EXPECT_FALSE(deliver_chat_admission(request, 0, {}));
  EXPECT_EQ(controller.http_response().status_code(), 429);
  EXPECT_EQ(controller.response_attachment().to_string(), body);
}

TEST(RequestOutputTest, InvalidGenerationBeforeAdmissionLeavesStreamUnopened) {
  brpc::Controller controller;
  xllm::proto::ChatRequest rpc_request;
  xllm::proto::ChatResponse response;
  Request request;
  auto call = std::make_shared<ChatCallData>(&controller,
                                             true,
                                             brpc::DoNothing(),
                                             &rpc_request,
                                             &response,
                                             nullptr,
                                             true);
  request.awaiting_chat_admission = true;
  request.call_data = call;
  ResponseHandler handler;
  request.output_callback = [&](const llm::RequestOutput& output) {
    return handler.send_delta_to_client(call, output);
  };
  EXPECT_EQ(deliver_request_output(request, llm::RequestOutput{}), true);
  EXPECT_TRUE(controller.Failed());
  EXPECT_NE(controller.http_response().content_type(), "text/event-stream");
  EXPECT_FALSE(deliver_chat_admission(request, 0, {}));
}

TEST(RequestOutputTest, FirstGenerationConfirmsAdmissionBeforeLateRpcFailure) {
  brpc::Controller controller;
  xllm::proto::ChatRequest rpc_request;
  xllm::proto::ChatResponse response;
  Request request;
  request.awaiting_chat_admission = true;
  request.call_data = std::make_shared<ChatCallData>(
      &controller, false, brpc::DoNothing(), &rpc_request, &response);
  request.output_callback = [](const llm::RequestOutput&) { return true; };
  llm::RequestOutput output;
  output.finished_on_prefill_instance = true;
  EXPECT_FALSE(deliver_request_output(request, output).has_value());
  EXPECT_FALSE(deliver_chat_admission(request, 503, "late transport error"));
  EXPECT_FALSE(request.output_finished);
  EXPECT_TRUE(controller.response_attachment().empty());
}

TEST(RequestOutputTest, ErrorTerminatesExactlyOnce) {
  Request request;
  int32_t callbacks = 0;
  request.output_callback = [&callbacks](const llm::RequestOutput&) {
    ++callbacks;
    return true;
  };
  EXPECT_EQ(deliver_request_output(request, cancellation()), true);
  EXPECT_FALSE(deliver_request_output(request, cancellation()).has_value());
  EXPECT_FALSE(
      deliver_request_output(request, llm::RequestOutput{}).has_value());
  EXPECT_EQ(callbacks, 1);
}

TEST(RequestOutputTest, SuccessfulTerminalOutputSuppressesLaterCancellation) {
  Request request;
  int32_t callbacks = 0;
  request.output_callback = [&callbacks](const llm::RequestOutput&) {
    ++callbacks;
    return true;
  };
  llm::RequestOutput output;
  output.finished = true;
  EXPECT_EQ(deliver_request_output(request, output), false);
  EXPECT_FALSE(deliver_request_output(request, cancellation()).has_value());
  EXPECT_EQ(callbacks, 1);
}

TEST(RequestOutputTest, CallbackFailureSuppressesRemainingOutputs) {
  Request request;
  int32_t callbacks = 0;
  request.output_callback = [&callbacks](const llm::RequestOutput&) {
    ++callbacks;
    return false;
  };
  EXPECT_EQ(deliver_request_output(request, llm::RequestOutput{}), true);
  EXPECT_FALSE(deliver_request_output(request, cancellation()).has_value());
  EXPECT_EQ(callbacks, 1);
}

}  // namespace
}  // namespace xllm_service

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

#include <brpc/controller.h>
#include <butil/iobuf.h>
#include <glog/logging.h>
#include <json2pb/pb_to_json.h>

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "anthropic.pb.h"
#include "chat.pb.h"
#include "common/xllm/status.h"
#include "completion.pb.h"

namespace xllm_service {

std::pair<int32_t, std::string> serialize_http_error(const llm::Status& status,
                                                     bool anthropic);

// Interface for the classes that are used to handle grpc requests.
class CallData {
 public:
  virtual ~CallData() = default;

  // returns true if the rpc is ok and the call data is not finished
  // returns false if the call data is finished and can be deleted
  virtual bool proceed(bool rpc_ok) = 0;

  virtual bool is_disconnected() const = 0;

  void get_x_request_id(std::string& x_request_id, brpc::Controller* ctrl) {
    x_request_id = "";
    if (ctrl->http_request().GetHeader("x-request-id")) {
      x_request_id = *ctrl->http_request().GetHeader("x-request-id");
    } else if (ctrl->http_request().GetHeader("x-ms-client-request-id")) {
      x_request_id = *ctrl->http_request().GetHeader("x-ms-client-request-id");
    } else if (ctrl->http_request().GetHeader("trace_id")) {
      x_request_id = *ctrl->http_request().GetHeader("trace_id");
    }
    return;
  }

  void get_x_request_time(std::string& x_request_time, brpc::Controller* ctrl) {
    x_request_time = "";
    if (ctrl->http_request().GetHeader("x-request-time")) {
      x_request_time = *ctrl->http_request().GetHeader("x-request-time");
    } else if (ctrl->http_request().GetHeader("x-request-timems")) {
      x_request_time = *ctrl->http_request().GetHeader("x-request-timems");
    }
    return;
  }

 public:
  std::string x_request_id;
  std::string x_request_time;
};

template <typename Request, typename Response>
class StreamCallData : public CallData {
 public:
  StreamCallData(
      brpc::Controller* controller,
      bool stream,
      ::google::protobuf::Closure* done,
      Request* request,
      Response* response,
      std::function<void(const std::string&)> trace_callback = nullptr,
      bool defer_stream_start = false)
      : controller_(controller),
        done_(done),
        request_(request),
        response_(response),
        trace_callback_(std::move(trace_callback)) {
    stream_ = stream;
    get_x_request_id(x_request_id, controller_);
    get_x_request_time(x_request_time, controller_);
    // The model RPC has no HTTP headers. Calls such as /models have no body.
    if (request_ != nullptr) {
      if (!x_request_id.empty()) {
        request_->set_x_request_id(x_request_id);
      }
      if (!x_request_time.empty()) {
        request_->set_x_request_time(x_request_time);
      }
    }

    controller_->http_response().set_content_type(
        "application/json; charset=utf-8");
    if (!defer_stream_start) {
      start_stream();
    }

    json_options_.bytes_to_base64 = false;
    json_options_.jsonify_empty_array = true;
  }

  ~StreamCallData() {
    if (done_) {
      done_->Run();
    }
  }

  void start_stream() {
    if (!stream_ || pa_) {
      return;
    }
    pa_ = controller_->CreateProgressiveAttachment();

    controller_->http_response().set_content_type("text/event-stream");
    controller_->http_response().set_status_code(200);
    controller_->http_response().SetHeader("Connection", "keep-alive");
    controller_->http_response().SetHeader("Cache-Control", "no-cache");
    std::exchange(done_, nullptr)->Run();
  }

  bool proceed(bool rpc_ok) override { return true; }

  void trace(const std::string& message) {
    if (trace_callback_) {
      trace_callback_(message);
    }
  }

  // For non stream response
  bool write_and_finish(const std::string& attachment /*json string*/) {
    if (trace_callback_) trace_callback_(attachment);
    controller_->response_attachment() = attachment;
    return true;
  }

  bool write_and_finish(const Response& response) {
    butil::IOBufAsZeroCopyOutputStream json_output(
        &controller_->response_attachment());
    std::string err_msg;
    if (!json2pb::ProtoMessageToJson(
            response, &json_output, json_options_, &err_msg)) {
      return finish_with_error(err_msg);
    }

    if (trace_callback_) {
      std::string str;
      controller_->response_attachment().copy_to(&str);
      trace_callback_(str);
    }

    return true;
  }

  // For non stream response
  bool finish_with_error(const std::string& error_message) {
    if (!pa_) {
      controller_->SetFailed(error_message);
    } else {
      io_buf_.clear();
      io_buf_.append(error_message);
      pa_->Write(io_buf_);
    }

    return true;
  }

  bool finish_with_error(const llm::Status& status) {
    constexpr bool kAnthropic =
        std::is_same_v<Response, ::xllm::proto::AnthropicMessagesResponse>;
    const auto [http_status, body] = serialize_http_error(status, kAnthropic);
    if constexpr (kAnthropic) {
      if (stream_) {
        finished_ = true;
        return write("event: error\ndata: " + body + "\n\n");
      }
    }
    return finish_with_http_error(http_status, body);
  }

  bool finish_with_http_error(int32_t http_status, const std::string& body) {
    if (pa_) {
      return write("data: " + body + "\n\n") && finish();
    }
    controller_->http_response().set_status_code(http_status);
    controller_->http_response().set_content_type("application/json");
    return write_and_finish(body);
  }

  // For stream response
  bool write(const butil::IOBuf& attachment_iobuf) {
    if (trace_callback_) {
      std::string str;
      attachment_iobuf.copy_to(&str);
      trace_callback_(str);
    }
    connection_status_ |= pa_->Write(attachment_iobuf);
    return true;
  }

  // For stream response
  bool write(const std::string& attachment) {
    if (trace_callback_) trace_callback_(attachment);
    io_buf_.clear();
    io_buf_.append(attachment);
    connection_status_ |= pa_->Write(io_buf_);
    if (attachment.find("data: [DONE]") != std::string::npos) {
      finished_ = true;
    }

    return true;
  }

  bool write(const Response& response) {
    io_buf_.clear();
    io_buf_.append("data: ");
    butil::IOBufAsZeroCopyOutputStream json_output(&io_buf_);
    std::string err_msg;
    if (!json2pb::ProtoMessageToJson(
            response, &json_output, json_options_, &err_msg)) {
      LOG(ERROR) << "Failed to convert proto to json: " << err_msg;
      return false;
    }
    io_buf_.append("\n\n");

    if (trace_callback_) {
      std::string str;
      io_buf_.copy_to(&str);
      trace_callback_(str);
    }

    connection_status_ |= pa_->Write(io_buf_);
    return true;
  }

  bool finish() { return write("data: [DONE]\n\n"); }

  bool is_disconnected() const override {
    if (stream_) {
      return connection_status_ != 0;
    } else {
      if (controller_) {
        return controller_->IsCanceled();
      }
      return true;
    }
  }

  Request& request() { return *request_; }
  Response& response() { return *response_; }
  ::google::protobuf::Closure* done() { return done_; }
  bool finished() { return finished_; }

 private:
  brpc::Controller* controller_;
  ::google::protobuf::Closure* done_;

  Request* request_ = nullptr;
  Response* response_ = nullptr;

  bool stream_ = false;
  butil::intrusive_ptr<brpc::ProgressiveAttachment> pa_;
  butil::IOBuf io_buf_;

  bool finished_ = false;
  json2pb::Pb2JsonOptions json_options_;
  std::function<void(const std::string&)> trace_callback_;

  std::atomic<int> connection_status_{0};
};

using CompletionCallData = StreamCallData<::xllm::proto::CompletionRequest,
                                          ::xllm::proto::CompletionResponse>;

class ChatCallData final : public StreamCallData<::xllm::proto::ChatRequest,
                                                 ::xllm::proto::ChatResponse> {
 public:
  using Base =
      StreamCallData<::xllm::proto::ChatRequest, ::xllm::proto::ChatResponse>;

  using Base::Base;
  using Base::write;
  using Base::write_and_finish;

  ChatCallData(brpc::Controller* controller,
               bool stream,
               ::google::protobuf::Closure* done,
               std::unique_ptr<::xllm::proto::ChatRequest> request,
               std::unique_ptr<::xllm::proto::ChatResponse> response,
               bool defer_stream_start = false)
      : Base(controller,
             stream,
             done,
             request.get(),
             response.get(),
             nullptr,
             defer_stream_start),
        owned_request_(std::move(request)),
        owned_response_(std::move(response)) {}

  bool write_and_finish(const ::xllm::proto::ChatResponse& response);
  bool write(const ::xllm::proto::ChatResponse& response);

 private:
  std::unique_ptr<::xllm::proto::ChatRequest> owned_request_;
  std::unique_ptr<::xllm::proto::ChatResponse> owned_response_;
};

class AnthropicCallData
    : public StreamCallData<::xllm::proto::ChatRequest,
                            ::xllm::proto::AnthropicMessagesResponse> {
 public:
  using Base = StreamCallData<::xllm::proto::ChatRequest,
                              ::xllm::proto::AnthropicMessagesResponse>;
  using Base::Base;
};

}  // namespace xllm_service

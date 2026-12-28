/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <brpc/closure_guard.h>
#include <brpc/controller.h>

#include <cstdint>
#include <memory>
#include <string>

namespace xllm_omni {
class DiTMaster;

namespace api_service {
class VideoHttpResponse final {
 public:
  VideoHttpResponse(brpc::Controller* ctrl, google::protobuf::Closure* done)
      : ctrl_(ctrl), done_(done) {}

  static bool is_sync(const brpc::HttpHeader& request) {
    return request.method() == brpc::HTTP_METHOD_POST &&
           request.uri().path() == "/v1/videos/sync";
  }

  static const char* validate_outputs(const brpc::HttpHeader& request,
                                      int32_t count) {
    return is_sync(request) && count != 1
               ? "/v1/videos/sync requires num_outputs_per_prompt=1"
               : nullptr;
  }

  void write_video(const std::string& video) {
    ctrl_->http_response().set_content_type("video/mp4");
    ctrl_->response_attachment().append(video);
  }

  brpc::Controller* controller() const { return ctrl_; }

 private:
  brpc::Controller* ctrl_;
  brpc::ClosureGuard done_;
};
}  // namespace api_service

class VideoJobService final {
 public:
  VideoJobService(DiTMaster* master, const std::string& model);
  ~VideoJobService();
  void prepare_for_shutdown();
  void process(brpc::Controller* ctrl, google::protobuf::Closure* done);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace xllm_omni

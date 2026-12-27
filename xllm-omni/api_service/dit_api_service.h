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

#include <memory>
#include <string>
#include <vector>

#include "xllm-omni/api_service/image_generation_service_impl.h"
#include "xllm-omni/api_service/video_generation_service_impl.h"
#include "xllm-omni/proto/xllm_omni_service.pb.h"
#include "xllm/server/server_backend.h"

namespace xllm_omni {

class DiTAPIService final : public xllm::proto::XllmOmniAPIService,
                            public xllm::BackendService {
 public:
  DiTAPIService(DiTMaster* master, const std::vector<std::string>& model_names);

  bool register_service(brpc::Server& server) override;
  void prepare_for_shutdown() override;

  void ImageGeneration(::google::protobuf::RpcController* controller,
                       const xllm::proto::ImageGenerationRequest* request,
                       xllm::proto::ImageGenerationResponse* response,
                       ::google::protobuf::Closure* done) override;

  void ImageGenerationHttp(::google::protobuf::RpcController* controller,
                           const xllm::proto::HttpRequest* request,
                           xllm::proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) override;

  void VideoGeneration(::google::protobuf::RpcController* controller,
                       const xllm::proto::VideoGenerationRequest* request,
                       xllm::proto::VideoGenerationResponse* response,
                       ::google::protobuf::Closure* done) override;

  void AsyncVideoGenerationHttp(::google::protobuf::RpcController* controller,
                                const xllm::proto::HttpRequest* request,
                                xllm::proto::HttpResponse* response,
                                ::google::protobuf::Closure* done) override;

  void VideoGenerationHttp(::google::protobuf::RpcController* controller,
                           const xllm::proto::HttpRequest* request,
                           xllm::proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) override;

 private:
  std::unique_ptr<ImageGenerationServiceImpl> image_generation_service_impl_;
  std::unique_ptr<VideoGenerationServiceImpl> video_generation_service_impl_;
};

}  // namespace xllm_omni

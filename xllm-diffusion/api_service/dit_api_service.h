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
#include "api_service/api_service.h"
#include "xllm-diffusion/api_service/audio_generation_service_impl.h"
#include "xllm-diffusion/api_service/image_generation_service_impl.h"
#include "xllm-diffusion/api_service/video_generation_service_impl.h"

namespace xllm {
class DiTMaster;
class DiTAPIService final : public APIService {
 public:
  DiTAPIService(DiTMaster* master,
                const std::vector<std::string>& names,
                const std::vector<std::string>& repositories,
                const std::vector<std::string>& versions);
  void ImageGeneration(::google::protobuf::RpcController* controller,
                       const proto::ImageGenerationRequest* request,
                       proto::ImageGenerationResponse* response,
                       ::google::protobuf::Closure* done) override;
  void ImageGenerationHttp(::google::protobuf::RpcController* controller,
                           const proto::HttpRequest* request,
                           proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) override;
  void AudioGeneration(::google::protobuf::RpcController* controller,
                       const proto::AudioGenerationRequest* request,
                       proto::AudioGenerationResponse* response,
                       ::google::protobuf::Closure* done) override;
  void AudioGenerationHttp(::google::protobuf::RpcController* controller,
                           const proto::HttpRequest* request,
                           proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) override;
  void VideoGeneration(::google::protobuf::RpcController* controller,
                       const proto::VideoGenerationRequest* request,
                       proto::VideoGenerationResponse* response,
                       ::google::protobuf::Closure* done) override;
  void VideoGenerationHttp(::google::protobuf::RpcController* controller,
                           const proto::HttpRequest* request,
                           proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) override;

 private:
  std::unique_ptr<ImageGenerationServiceImpl> image_generation_service_impl_;
  std::unique_ptr<AudioGenerationServiceImpl> audio_generation_service_impl_;
  std::unique_ptr<VideoGenerationServiceImpl> video_generation_service_impl_;
};
}  // namespace xllm

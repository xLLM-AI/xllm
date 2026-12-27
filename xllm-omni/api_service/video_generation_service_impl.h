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
#include <absl/container/flat_hash_set.h>

#include "xllm-omni/proto/video_generation.pb.h"
#include "xllm/api_service/api_service_impl.h"
#include "xllm/api_service/non_stream_call.h"

namespace xllm_omni {

using VideoGenerationCall =
    xllm::NonStreamCall<xllm::proto::VideoGenerationRequest,
                        xllm::proto::VideoGenerationResponse>;
class DiTMaster;
class VideoJobService;
// Handles /v1/video/generation requests
class VideoGenerationServiceImpl final
    : public xllm::APIServiceImpl<VideoGenerationCall> {
 public:
  VideoGenerationServiceImpl(DiTMaster* master,
                             const std::vector<std::string>& models);

  void prepare_for_shutdown();
  void process_async_impl(std::shared_ptr<VideoGenerationCall> call);
  void process_jobs(brpc::Controller* ctrl, google::protobuf::Closure* done);

 private:
  DISALLOW_COPY_AND_ASSIGN(VideoGenerationServiceImpl);
  DiTMaster* master_ = nullptr;
  std::shared_ptr<VideoJobService> video_job_service_;
};

}  // namespace xllm_omni

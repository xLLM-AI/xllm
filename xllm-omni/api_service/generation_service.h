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

#include <absl/container/flat_hash_set.h>

#include <memory>
#include <string>
#include <vector>

#include "xllm-omni/api_service/image_service.h"
#include "xllm-omni/api_service/video_jobs_service.h"
#include "xllm-omni/proto/image_generation.pb.h"
#include "xllm-omni/proto/video_generation.pb.h"
#include "xllm/api_service/non_stream_call.h"

namespace xllm_omni {

using ImageGenerationCall =
    xllm::NonStreamCall<xllm::proto::ImageGenerationRequest,
                        xllm::proto::ImageGenerationResponse>;
using VideoGenerationCall =
    xllm::NonStreamCall<xllm::proto::VideoGenerationRequest,
                        xllm::proto::VideoGenerationResponse>;

class GenerationService final {
 public:
  GenerationService(DiTMaster* master, const std::vector<std::string>& models);

  void process_async(std::shared_ptr<ImageGenerationCall> call);
  void process_async(std::shared_ptr<VideoGenerationCall> call);
  void process_images(brpc::Controller* ctrl, google::protobuf::Closure* done);
  void process_jobs(brpc::Controller* ctrl, google::protobuf::Closure* done);
  void prepare_for_shutdown();

 private:
  DiTMaster* master_;
  absl::flat_hash_set<std::string> models_;
  std::unique_ptr<ImageService> image_service_;
  std::unique_ptr<VideoJobService> video_job_service_;
};

}  // namespace xllm_omni

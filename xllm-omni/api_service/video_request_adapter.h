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

#include <pybind11/pytypes.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "xllm-omni/core/framework/model_policy/dit_request_policy.h"
#include "xllm-omni/proto/video_generation.pb.h"
#include "xllm/api_service/multipart_form_data.h"
#include "xllm/core/common/types.h"

namespace butil {
class IOBuf;
}

namespace xllm_omni {
class DiTRequestControl;

namespace api_service {
class __attribute__((visibility("hidden"))) ParsedVideoRequest final {
 public:
  ~ParsedVideoRequest();

  xllm::proto::VideoGenerationRequest request;
  std::string x_request_id;
  std::string task;
  std::string size;
  int32_t num_frames = 0;
  int32_t num_outputs_per_prompt = 0;
  bool cache_hit = false;

 private:
  friend class VideoRequestAdapter;
  pybind11::object spec_;
  pybind11::object cached_;
};

class __attribute__((visibility("hidden"))) VideoRequestAdapter final {
 public:
  VideoRequestAdapter(const std::string& path,
                      const std::string& model,
                      VideoRequestPolicy policy);
  ~VideoRequestAdapter();

  // Admission validates the request before queuing any media decoding.
  xllm::Status parse(const butil::IOBuf& body,
                     const xllm::api_service::MultipartFormData* form,
                     ParsedVideoRequest& parsed) const;

  xllm::Status prepare(ParsedVideoRequest& parsed,
                       DiTRequestParams& params,
                       DiTRequestControl& control,
                       const std::function<bool(size_t)>& reserve_media) const;

 private:
  VideoRequestPolicy policy_;
  pybind11::object processor_;
};
}  // namespace api_service
}  // namespace xllm_omni

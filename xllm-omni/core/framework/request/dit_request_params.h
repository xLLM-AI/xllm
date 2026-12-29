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
#include <torch/types.h>

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "xllm-omni/core/framework/request/dit_request_state.h"
#include "xllm-omni/proto/image_generation.pb.h"
#include "xllm-omni/proto/video_generation.pb.h"
#include "xllm/core/common/types.h"
#include "xllm/core/util/binary_payload.h"
#include "xllm/proto/tensor.pb.h"

namespace xllm_omni {

const char* minimax_h3_generation_reject_reason(
    const DiTGenerationParams& generation_params);
const char* minimax_h3_media_reject_reason(const DiTMediaSources& media_sources,
                                           bool is_ref2va);
const char* minimax_h3_reference_reject_reason(size_t images,
                                               size_t videos,
                                               size_t audio);

class DiTRequestParams final {
 public:
  DiTRequestParams() = default;
  DiTRequestParams(const xllm::proto::ImageGenerationRequest& request,
                   const std::string& x_rid,
                   const std::string& x_rtime,
                   const xllm::BinaryPayload& request_payload = {},
                   const DiTGenerationParams& defaults = {});
  DiTRequestParams(const xllm::proto::VideoGenerationRequest& request,
                   const std::string& x_rid,
                   const std::string& x_rtime,
                   const xllm::BinaryPayload& request_payload = {},
                   const std::function<bool(size_t)>& reserve_media = {});

  [[nodiscard]] xllm::Status validate() const;

  // request id
  std::string request_id;
  std::string x_request_id;
  std::string x_request_time;

  std::string model;

  DiTRequestKind request_kind = DiTRequestKind::kImage;

  DiTInputParams input_params;
  // Mandatory: Generation control parameters (encapsulates all fields related
  // to "image generation process")
  DiTGenerationParams generation_params;
  std::shared_ptr<DiTRequestControl> control;

  xllm::Status request_parse_status;
  std::string output_type = "base64";
};

}  // namespace xllm_omni

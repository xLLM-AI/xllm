#pragma once
#include <torch/types.h>

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "audio_generation.pb.h"
#include "core/util/binary_payload.h"
#include "dit_request_output.h"
#include "dit_request_state.h"
#include "image_generation.pb.h"
#include "request.h"
#include "tensor.pb.h"
#include "video_generation.pb.h"
namespace xllm {

const char* minimax_h3_generation_reject_reason(
    const DiTGenerationParams& generation_params);
const char* minimax_h3_media_reject_reason(const DiTMediaSources& media_sources,
                                           bool is_ref2va);
const char* minimax_h3_reference_reject_reason(size_t images,
                                               size_t videos,
                                               size_t audio);

struct DiTRequestParams {
  DiTRequestParams() = default;
  DiTRequestParams(const proto::ImageGenerationRequest& request,
                   const std::string& x_rid,
                   const std::string& x_rtime,
                   const BinaryPayload& request_payload = {});
  DiTRequestParams(const proto::AudioGenerationRequest& request,
                   const std::string& x_rid,
                   const std::string& x_rtime,
                   const BinaryPayload& request_payload = {});
  DiTRequestParams(const proto::VideoGenerationRequest& request,
                   const std::string& x_rid,
                   const std::string& x_rtime,
                   const BinaryPayload& request_payload = {},
                   const std::function<bool(size_t)>& reserve_media = {});

  bool verify_params(DiTOutputCallback callback) const;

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

  Status request_parse_status;
  std::string output_type = "base64";
};

}  // namespace xllm

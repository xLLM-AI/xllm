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

#include "xllm-omni/core/framework/request/dit_request.h"

#include <glog/logging.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "xllm/api_service/call.h"
#include "xllm/core/framework/multimodal/mm_codec.h"

namespace xllm_omni {
namespace {

torch::Tensor to_audio_encoder_tensor(const torch::Tensor& tensor) {
  torch::Tensor audio = tensor.cpu().to(torch::kFloat32).contiguous();
  if (audio.dim() == 3 && audio.size(1) == 1) {
    audio = audio.squeeze(1);
  }
  if (audio.dim() == 3 && audio.size(0) == 1) {
    audio = audio.squeeze(0);
  }
  CHECK_EQ(audio.dim(), 2)
      << "Audio output must have shape [channels, samples], got "
      << audio.sizes();
  return audio;
}

// Stamps per-candidate identity shared by every generate_*_outputs caller.
void fill_output_identity(DiTGenerationOutput& output,
                          int32_t index,
                          const DiTGenerationParams& params) {
  output.index = index;
  output.seed = params.seed;
  output.seed_is_set = params.seed_is_set;
}

}  // namespace

DiTRequest::DiTRequest(const std::string& request_id,
                       const std::string& x_request_id,
                       const std::string& x_request_time,
                       DiTRequestState state,
                       const std::string& service_request_id,
                       const std::string& source_xservice_addr,
                       xllm::RateLimiter* rate_limiter)
    : xllm::RequestBase(request_id,
                        x_request_id,
                        x_request_time,
                        service_request_id,
                        source_xservice_addr,
                        rate_limiter),
      state_(std::move(state)) {}

bool DiTRequest::finished() const { return true; }

void DiTRequest::log_statistic(double total_latency) {
  LOG(INFO) << "x-request-id: " << x_request_id_ << ", "
            << "x-request-time: " << x_request_time_ << ", "
            << "request_id: " << request_id_ << ", "
            << "total_latency: " << total_latency * 1000 << "ms";
}

bool DiTRequest::cancel_if_disconnected() {
  xllm::Call* call = state_.call().value_or(nullptr);
  if (call == nullptr || !call->is_disconnected()) {
    return false;
  }
  set_cancel();
  return true;
}

void DiTRequest::handle_forward_output(torch::Tensor output,
                                       torch::Tensor audio_output) {
  const auto& params = state_.generation_params();
  const uint32_t output_count = state_.request_kind() == DiTRequestKind::kVideo
                                    ? params.num_videos_per_prompt
                                    : params.num_images_per_prompt;
  output_.tensors = torch::chunk(output, static_cast<int32_t>(output_count));
  if (audio_output.defined()) {
    output_.audio_tensors = torch::chunk(
        audio_output, static_cast<int32_t>(output_.tensors.size()));
  }
}

std::vector<DiTGenerationOutput> DiTRequest::generate_image_outputs() const {
  const DiTGenerationParams& params = state_.generation_params();
  CHECK_EQ(output_.tensors.size(), params.num_images_per_prompt);

  std::vector<DiTGenerationOutput> outputs;
  outputs.reserve(output_.tensors.size());
  xllm::OpenCVImageEncoder encoder;
  for (size_t index = 0; index < output_.tensors.size(); ++index) {
    torch::Tensor tensor = output_.tensors[index]
                               .squeeze(0)
                               .cpu()
                               .to(torch::kFloat32)
                               .contiguous();
    CHECK_EQ(tensor.dim(), 3);
    DiTGenerationOutput output;
    fill_output_identity(output, index, params);
    output.height = params.height;
    output.width = params.width;
    CHECK(encoder.encode(tensor, output.image));
    outputs.emplace_back(std::move(output));
  }
  return outputs;
}

std::vector<DiTGenerationOutput> DiTRequest::generate_video_outputs() const {
  const DiTGenerationParams& params = state_.generation_params();
  CHECK_EQ(output_.tensors.size(), params.num_videos_per_prompt);
  CHECK(output_.audio_tensors.empty() ||
        output_.audio_tensors.size() == output_.tensors.size());

  std::vector<DiTGenerationOutput> outputs;
  outputs.reserve(output_.tensors.size());
  for (size_t index = 0; index < output_.tensors.size(); ++index) {
    torch::Tensor tensor = output_.tensors[index].squeeze(0).cpu();
    if (tensor.scalar_type() != torch::kUInt8) {
      tensor = tensor.to(torch::kFloat32);
    }
    tensor = tensor.contiguous();
    CHECK_EQ(tensor.dim(), 4);
    const bool packed_rgb = xllm::FFmpegVideoEncoder::is_packed_rgb24(tensor);
    DiTGenerationOutput output;
    fill_output_identity(output, index, params);
    output.height = static_cast<int32_t>(tensor.size(packed_rgb ? 1 : 2));
    output.width = static_cast<int32_t>(tensor.size(packed_rgb ? 2 : 3));
    output.num_frames = static_cast<int32_t>(tensor.size(0));
    output.video_fps = params.video_fps;
    xllm::FFmpegVideoEncoder encoder;
    if (output_.audio_tensors.empty()) {
      CHECK(encoder.encode(tensor, params.video_fps, "mp4", output.video));
    } else {
      torch::Tensor audio =
          to_audio_encoder_tensor(output_.audio_tensors[index]);
      CHECK(encoder.encode(tensor,
                           audio,
                           params.video_fps,
                           params.audio_sampling_rate,
                           "mp4",
                           output.video));
    }
    outputs.emplace_back(std::move(output));
  }
  return outputs;
}

const DiTRequestOutput DiTRequest::generate_output() {
  DiTRequestOutput output;
  output.request_id = request_id_;
  output.service_request_id = service_request_id_;
  output.status = xllm::Status(xllm::StatusCode::OK);
  output.finished = finished();
  output.cancelled = cancelled();

  switch (state_.request_kind()) {
    case DiTRequestKind::kImage:
      output.outputs = generate_image_outputs();
      break;
    case DiTRequestKind::kVideo:
      output.outputs = generate_video_outputs();
      break;
  }
  return output;
}

}  // namespace xllm_omni

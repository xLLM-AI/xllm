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

#include "xllm-omni/api_service/generation_service.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/closure_guard.h>
#include <butil/base64.h>
#include <glog/logging.h>

#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>

#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm-omni/core/framework/config/dit_video_config.h"
#include "xllm-omni/core/framework/request/dit_request_output.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/api_service/mm_service_utils.h"
#include "xllm/core/common/types.h"
#include "xllm/core/util/binary_payload.h"

namespace xllm_omni {
namespace {

bool send_result(ImageGenerationCall& call,
                 const std::string& request_id,
                 int64_t created_time,
                 const std::string& model,
                 bool use_binary_output,
                 const DiTRequestOutput& req_output) {
  auto& response = call.response();
  auto* proto_output = xllm::mm_service_utils::initialize_generation_response(
      response, request_id, created_time, model);
  const std::vector<DiTGenerationOutput>& outputs = req_output.outputs;
  proto_output->mutable_results()->Reserve(outputs.size());

  std::string image;
  std::string binary_payload;
  if (use_binary_output &&
      !xllm::mm_service_utils::reserve_binary_payload(
          outputs,
          [](const DiTGenerationOutput& output) -> std::string_view {
            return output.image;
          },
          binary_payload)) {
    return call.finish_with_error(xllm::StatusCode::UNKNOWN,
                                  "Binary image payload size overflow");
  }
  for (const auto& output : outputs) {
    xllm::proto::ImageGenData* proto_result = proto_output->add_results();

    if (use_binary_output) {
      xllm::mm_service_utils::fill_media_source(
          output.image,
          /*name=*/"image",
          /*use_binary=*/true,
          *proto_result->mutable_image_source(),
          binary_payload);
    } else {
      image.clear();
      butil::Base64Encode(output.image, &image);
      proto_result->set_image(image);
    }
    proto_result->set_width(output.width);
    proto_result->set_height(output.height);
    proto_result->set_seed(output.seed);
  }
  return use_binary_output ? call.write_and_finish(response, binary_payload)
                           : call.write_and_finish(response);
}

bool send_result(VideoGenerationCall& call,
                 const std::string& request_id,
                 int64_t created_time,
                 const std::string& model,
                 bool use_binary_output,
                 const DiTRequestOutput& req_output) {
  auto& response = call.response();
  auto* proto_output = xllm::mm_service_utils::initialize_generation_response(
      response, request_id, created_time, model);
  const std::vector<DiTGenerationOutput>& outputs = req_output.outputs;
  proto_output->mutable_results()->Reserve(outputs.size());

  std::string binary_payload;
  if (use_binary_output &&
      !xllm::mm_service_utils::reserve_binary_payload(
          outputs,
          [](const DiTGenerationOutput& output) -> std::string_view {
            return output.video;
          },
          binary_payload)) {
    return call.finish_with_error(xllm::StatusCode::UNKNOWN,
                                  "Binary video payload size overflow");
  }
  for (const auto& output : outputs) {
    auto* proto_result = proto_output->add_results();

    xllm::mm_service_utils::fill_media_source(output.video,
                                              /*name=*/"video",
                                              use_binary_output,
                                              *proto_result->mutable_video(),
                                              binary_payload);

    proto_result->set_width(output.width);
    proto_result->set_height(output.height);
    proto_result->set_seed(output.seed);
    proto_result->set_num_frames(output.num_frames);
    proto_result->set_fps(output.video_fps);
  }
  return use_binary_output ? call.write_and_finish(response, binary_payload)
                           : call.write_and_finish(response);
}

template <typename CallT, typename... RequestArgs>
void submit_generation(DiTMaster& master,
                       std::shared_ptr<CallT> call,
                       const RequestArgs&... request_args) {
  DiTRequestParams params(call->request(),
                          call->get_x_request_id(),
                          call->get_x_request_time(),
                          xllm::BinaryPayload(call->take_request_iobuf()),
                          request_args...);
  auto callback = [call,
                   request_id = params.request_id,
                   model = call->request().model(),
                   use_binary_output = params.output_type == "binary",
                   created_time = absl::ToUnixSeconds(absl::Now())](
                      const DiTRequestOutput& output) {
    if (output.status && !output.status->ok()) {
      return call->finish_with_error(output.status->code(),
                                     output.status->message());
    }
    return send_result(
        *call, request_id, created_time, model, use_binary_output, output);
  };

  auto submit = [&] {
    master.handle_request(std::move(params), call.get(), std::move(callback));
  };
  if constexpr (std::is_same_v<CallT, VideoGenerationCall>) {
    call->submit_with_admission(*master.get_rate_limiter(), submit);
  } else {
    submit();
  }
}

}  // namespace

GenerationService::GenerationService(DiTMaster* master,
                                     const std::vector<std::string>& models)
    : master_(master), models_(models.begin(), models.end()) {
  CHECK(master_ != nullptr);
  CHECK(!models_.empty());
  if (!DiTVideoConfig::get_instance().dit_video_encoder_device().empty()) {
    video_job_service_ =
        std::make_unique<VideoJobService>(master_, models.front());
  } else {
    image_service_ = std::make_unique<ImageService>(master_, models.front());
  }
}

void GenerationService::process_images(brpc::Controller* ctrl,
                                       google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (!image_service_) {
    ctrl->http_response().set_status_code(404);
    return;
  }
  image_service_->process(ctrl, guard.release());
}

void GenerationService::prepare_for_shutdown() {
  if (image_service_) {
    image_service_->prepare_for_shutdown();
  }
  if (video_job_service_) {
    video_job_service_->prepare_for_shutdown();
  }
}

void GenerationService::process_jobs(brpc::Controller* ctrl,
                                     google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (!video_job_service_) {
    ctrl->http_response().set_status_code(404);
    return;
  }
  video_job_service_->process(ctrl, guard.release());
}

void GenerationService::process_async(
    std::shared_ptr<ImageGenerationCall> call) {
  if (!models_.contains(call->request().model())) {
    call->finish_with_error(xllm::StatusCode::UNKNOWN, "Model not supported");
    return;
  }

  if (master_->get_rate_limiter()->is_limited()) {
    call->finish_with_error(
        xllm::StatusCode::RESOURCE_EXHAUSTED,
        "The number of concurrent requests has reached the limit.");
    return;
  }
  submit_generation(*master_, std::move(call), master_->image_defaults());
}

void GenerationService::process_async(
    std::shared_ptr<VideoGenerationCall> call) {
  if (!models_.contains(call->request().model())) {
    call->finish_with_error(xllm::StatusCode::UNKNOWN, "Model not supported");
    return;
  }
  submit_generation(*master_, std::move(call));
}

}  // namespace xllm_omni

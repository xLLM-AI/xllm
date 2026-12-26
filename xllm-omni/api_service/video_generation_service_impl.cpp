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

#include "xllm-omni/api_service/video_generation_service_impl.h"

#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xllm-omni/api_service/video_jobs_service.h"
#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm-omni/core/framework/config/dit_config.h"
#include "xllm-omni/core/framework/request/dit_request_params.h"
#include "xllm/api_service/mm_service_utils.h"
#include "xllm/core/util/binary_payload.h"

namespace xllm_omni {

namespace {

bool send_result_to_client_brpc(std::shared_ptr<VideoGenerationCall> call,
                                const std::string& request_id,
                                int64_t created_time,
                                const std::string& model,
                                const std::string& output_type,
                                const DiTRequestOutput& req_output) {
  auto& response = call->response();
  auto* proto_output = xllm::mm_service_utils::initialize_generation_response(
      response, request_id, created_time, model);
  const std::vector<DiTGenerationOutput>& outputs = req_output.outputs;
  proto_output->mutable_results()->Reserve(outputs.size());

  const bool use_binary_output = output_type == "binary";
  std::string binary_payload;
  if (use_binary_output &&
      !xllm::mm_service_utils::reserve_binary_payload(
          outputs,
          [](const DiTGenerationOutput& output) -> std::string_view {
            return output.video;
          },
          binary_payload)) {
    return call->finish_with_error(xllm::StatusCode::UNKNOWN,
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
  return use_binary_output ? call->write_and_finish(response, binary_payload)
                           : call->write_and_finish(response);
}

}  // namespace

VideoGenerationServiceImpl::VideoGenerationServiceImpl(
    DiTMaster* master,
    const std::vector<std::string>& models)
    : xllm::APIServiceImpl<VideoGenerationCall>(models), master_{master} {
  CHECK(master_ != nullptr);
  if (!DiTConfig::get_instance().dit_video_encoder_device().empty()) {
    video_job_service_ =
        std::make_shared<VideoJobService>(master_, models.at(0));
  }
}

void VideoGenerationServiceImpl::prepare_for_shutdown() {
  if (video_job_service_) {
    video_job_service_->prepare_for_shutdown();
  }
}

void VideoGenerationServiceImpl::process_jobs(brpc::Controller* ctrl,
                                              google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (!video_job_service_) {
    ctrl->http_response().set_status_code(404);
    return;
  }
  video_job_service_->process(ctrl, guard.release());
}

void VideoGenerationServiceImpl::process_async_impl(
    std::shared_ptr<VideoGenerationCall> call) {
  const auto& rpc_request = call->request();
  const auto& model = rpc_request.model();
  if (!models_.contains(model)) {
    call->finish_with_error(xllm::StatusCode::UNKNOWN, "Model not supported");
    return;
  }

  DiTRequestParams request_params(
      rpc_request,
      call->get_x_request_id(),
      call->get_x_request_time(),
      xllm::BinaryPayload(call->take_request_iobuf()));

  std::string saved_request_id = request_params.request_id;
  std::string output_type = request_params.output_type;
  auto callback = [call,
                   model,
                   request_id = std::move(saved_request_id),
                   output_type = std::move(output_type),
                   created_time = absl::ToUnixSeconds(absl::Now())](
                      const DiTRequestOutput& req_output) -> bool {
    if (req_output.status.has_value()) {
      const auto& status = req_output.status.value();
      if (!status.ok()) {
        return call->finish_with_error(status.code(), status.message());
      }
    }

    return send_result_to_client_brpc(
        call, request_id, created_time, model, output_type, req_output);
  };
  call->submit_with_admission(*master_->get_rate_limiter(), [&] {
    master_->handle_request(
        std::move(request_params), call.get(), std::move(callback));
  });
}

}  // namespace xllm_omni

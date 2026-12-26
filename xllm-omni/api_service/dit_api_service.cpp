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

#include "xllm-omni/api_service/dit_api_service.h"

#include <brpc/callback.h>
#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <butil/iobuf.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/util/json_util.h>
#include <json2pb/json_to_pb.h>

#include <charconv>
#include <limits>
#include <type_traits>

#include "xllm-omni/core/distributed_runtime/dit_master.h"
#include "xllm/api_service/request_dispatch.h"
#include "xllm/api_service/request_id.h"
#include "xllm/api_service/rpc_request_metrics.h"
#include "xllm/core/common/constants.h"
#include "xllm/core/common/metrics.h"
#include "xllm/core/framework/config/distributed_config.h"
#include "xllm/core/util/closure_guard.h"

namespace xllm_omni {
namespace {

size_t get_json_content_length(const brpc::Controller* ctrl) {
  const std::string* content_len =
      ctrl->http_request().GetHeader(xllm::kInferContentLength);
  if (content_len == nullptr) {
    content_len = ctrl->http_request().GetHeader(xllm::kContentLength);
  }
  if (content_len != nullptr) {
    size_t length = 0;
    const char* begin = content_len->data();
    const char* end = begin + content_len->size();
    const auto parsed = std::from_chars(begin, end, length);
    if (parsed.ec == std::errc{} && parsed.ptr == end) {
      return length;
    }
    LOG(ERROR) << "Invalid JSON content length.";
  } else {
    LOG(ERROR) << "Content-Length header is missing.";
  }
  return std::numeric_limits<size_t>::max();
}

template <typename CallT, typename Service>
void media_generation_http_impl(std::unique_ptr<Service>& service,
                                xllm::ClosureGuard& guard,
                                brpc::Controller* ctrl,
                                const xllm::proto::HttpRequest* request,
                                xllm::proto::HttpResponse* response) {
  const size_t json_content_length = get_json_content_length(ctrl);
  if (json_content_length == static_cast<size_t>(-1L)) {
    ctrl->SetFailed("JSON content length header is missing or invalid.");
    return;
  }
  const butil::IOBuf& attachment = ctrl->request_attachment();
  if (json_content_length > attachment.size() ||
      json_content_length >
          static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    ctrl->SetFailed("JSON content length exceeds request attachment.");
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<typename CallT::ReqType>(arena);
  // Arena allocations belong to brpc. Heap allocations need an owner until
  // the Call takes responsibility, including JSON parsing failure paths.
  std::unique_ptr<typename CallT::ReqType> request_owner(
      arena == nullptr ? req_pb : nullptr);

  butil::IOBufAsZeroCopyInputStream attachment_stream(attachment);
  google::protobuf::io::LimitingInputStream json_stream(
      &attachment_stream, static_cast<int64_t>(json_content_length));
  std::string error;
  bool parsed = false;
  if constexpr (std::is_same_v<typename CallT::ReqType,
                               xllm::proto::VideoGenerationRequest>) {
    // ProtoJSON honors explicit field names and rejects misspelled cache
    // options.
    std::string body;
    attachment.copy_to(&body, json_content_length);
    const auto status =
        google::protobuf::util::JsonStringToMessage(body, req_pb);
    parsed = status.ok();
    error = status.ToString();
  } else {
    json2pb::Json2PbOptions options;
    parsed = json2pb::JsonToProtoMessage(&json_stream, req_pb, options, &error);
  }
  if (!parsed) {
    ctrl->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  auto resp_pb =
      google::protobuf::Arena::CreateMessage<typename CallT::ResType>(arena);
  std::unique_ptr<typename CallT::ResType> response_owner(
      arena == nullptr ? resp_pb : nullptr);
  std::shared_ptr<xllm::Call> call =
      std::make_shared<CallT>(ctrl,
                              guard.release(),
                              req_pb,
                              resp_pb,
                              arena != nullptr,
                              /*is_http_request=*/true);
  request_owner.release();
  response_owner.release();
  service->process_async(call);
}

}  // namespace

DiTAPIService::DiTAPIService(
    DiTMaster* master,
    const std::vector<std::string>& model_names,
    const std::vector<std::string>& model_repository_names,
    const std::vector<std::string>& model_versions)
    : xllm::APIService(master,
                       model_names,
                       model_repository_names,
                       model_versions) {
  if (xllm::DistributedConfig::get_instance().node_rank() == 0) {
    image_generation_service_impl_ =
        std::make_unique<ImageGenerationServiceImpl>(master, model_names);
    video_generation_service_impl_ =
        std::make_unique<VideoGenerationServiceImpl>(master, model_names);
  }
}

std::string DiTAPIService::additional_routes() const {
  return "v1/image/generation => ImageGenerationHttp,"
         "v1/video/generation => VideoGenerationHttp,"
         "v1/videos => AsyncVideoGenerationHttp,"
         "v1/videos/* => AsyncVideoGenerationHttp";
}

void DiTAPIService::ImageGeneration(
    ::google::protobuf::RpcController* controller,
    const xllm::proto::ImageGenerationRequest* request,
    xllm::proto::ImageGenerationResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::process_typed_brpc_request<ImageGenerationCall,
                                   ImageGenerationServiceImpl>(
      image_generation_service_impl_,
      controller,
      request,
      response,
      done,
      "ImageGeneration");
}

void DiTAPIService::ImageGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const xllm::proto::HttpRequest* request,
    xllm::proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { xllm::request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        xllm::request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  xllm::api_service::ensure_http_x_request_id(ctrl);
  if (!image_generation_service_impl_) {
    ctrl->SetFailed("ImageGeneration service is not available on this server");
    return;
  }
  media_generation_http_impl<ImageGenerationCall>(
      image_generation_service_impl_, done_guard, ctrl, request, response);
}

void DiTAPIService::prepare_for_shutdown() {
  if (video_generation_service_impl_) {
    video_generation_service_impl_->prepare_for_shutdown();
  }
}

void DiTAPIService::VideoGeneration(
    ::google::protobuf::RpcController* controller,
    const xllm::proto::VideoGenerationRequest* request,
    xllm::proto::VideoGenerationResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::process_typed_brpc_request<VideoGenerationCall,
                                   VideoGenerationServiceImpl>(
      video_generation_service_impl_,
      controller,
      request,
      response,
      done,
      "VideoGeneration");
}

void DiTAPIService::AsyncVideoGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const xllm::proto::HttpRequest*,
    xllm::proto::HttpResponse*,
    ::google::protobuf::Closure* done) {
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  xllm::api_service::ensure_http_x_request_id(ctrl);
  xllm::request_in_metric(nullptr);
  // POST parsing can finish after this handler returns.
  brpc::ClosureGuard guard(brpc::NewCallback(
      +[](brpc::Controller* ctrl, google::protobuf::Closure* done) {
        const int status = ctrl->http_response().status_code();
        if (!ctrl->Failed() && status >= 400) {
          COUNTER_INC(server_request_total_fail);
          if (status == 429) {
            COUNTER_INC(server_request_total_limit);
          }
        } else {
          xllm::request_out_metric(ctrl);
        }
        done->Run();
      },
      ctrl,
      done));
  if (!video_generation_service_impl_) {
    ctrl->http_response().set_status_code(404);
    return;
  }
  video_generation_service_impl_->process_jobs(ctrl, guard.release());
}

void DiTAPIService::VideoGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const xllm::proto::HttpRequest* request,
    xllm::proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { xllm::request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        xllm::request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  xllm::api_service::ensure_http_x_request_id(ctrl);
  if (!video_generation_service_impl_) {
    ctrl->SetFailed("VideoGeneration service is not available on this server");
    return;
  }
  media_generation_http_impl<VideoGenerationCall>(
      video_generation_service_impl_, done_guard, ctrl, request, response);
}

}  // namespace xllm_omni

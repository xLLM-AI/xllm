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

#include "xllm-diffusion/api_service/dit_api_service.h"

#include <butil/iobuf.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/util/json_util.h>
#include <json2pb/json_to_pb.h>

#include <charconv>
#include <limits>
#include <string>
#include <type_traits>

#include "api_service/request_dispatch.h"
#include "core/common/constants.h"
#include "core/framework/config/distributed_config.h"
#include "xllm-diffusion/distributed_runtime/dit_master.h"

namespace xllm {
namespace {

template <typename Request>
bool parse_generation_request(brpc::Controller* controller, Request* request) {
  const auto& headers = controller->http_request();
  const std::string* length = headers.GetHeader(kInferContentLength);
  if (!length) {
    length = headers.GetHeader(kContentLength);
  }
  if (!length) {
    controller->SetFailed("JSON content length header is missing or invalid.");
    return false;
  }
  size_t json_bytes = 0;
  const char* end = length->data() + length->size();
  const auto parsed = std::from_chars(length->data(), end, json_bytes);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    controller->SetFailed("JSON content length header is missing or invalid.");
    return false;
  }
  const auto& attachment = controller->request_attachment();
  if (json_bytes > attachment.size() ||
      json_bytes > std::numeric_limits<int64_t>::max()) {
    controller->SetFailed("JSON content length exceeds request attachment.");
    return false;
  }

  if constexpr (std::is_same_v<Request, proto::VideoGenerationRequest>) {
    // ProtoJSON honors explicit field names and rejects misspelled cache
    // options.
    std::string body;
    attachment.copy_to(&body, json_bytes);
    const auto status =
        google::protobuf::util::JsonStringToMessage(body, request);
    if (!status.ok()) {
      controller->SetFailed(status.ToString());
      return false;
    }
  } else {
    // The remainder of the attachment can contain binary media.
    butil::IOBufAsZeroCopyInputStream stream(attachment);
    google::protobuf::io::LimitingInputStream json_stream(
        &stream, static_cast<int64_t>(json_bytes));
    std::string error;
    if (!json2pb::JsonToProtoMessage(
            &json_stream, request, json2pb::Json2PbOptions{}, &error)) {
      controller->SetFailed(error);
      return false;
    }
  }
  return true;
}

}  // namespace

DiTAPIService::DiTAPIService(DiTMaster* master,
                             const std::vector<std::string>& names,
                             const std::vector<std::string>& repositories,
                             const std::vector<std::string>& versions)
    : APIService(master, names, repositories, versions) {
  if (DistributedConfig::get_instance().node_rank() != 0) {
    return;
  }
  image_generation_service_impl_ =
      std::make_unique<ImageGenerationServiceImpl>(master, names);
  audio_generation_service_impl_ =
      std::make_unique<AudioGenerationServiceImpl>(master, names);
  video_generation_service_impl_ =
      std::make_unique<VideoGenerationServiceImpl>(master, names);
}

void DiTAPIService::ImageGeneration(
    ::google::protobuf::RpcController* controller,
    const proto::ImageGenerationRequest* request,
    proto::ImageGenerationResponse* response,
    ::google::protobuf::Closure* done) {
  api_service::process_typed_brpc_request(image_generation_service_impl_.get(),
                                          controller,
                                          request,
                                          response,
                                          done,
                                          "ImageGeneration");
}

void DiTAPIService::ImageGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  api_service::process_http_request(
      image_generation_service_impl_.get(),
      controller,
      request,
      response,
      done,
      "ImageGeneration",
      parse_generation_request<proto::ImageGenerationRequest>);
}

void DiTAPIService::AudioGeneration(
    ::google::protobuf::RpcController* controller,
    const proto::AudioGenerationRequest* request,
    proto::AudioGenerationResponse* response,
    ::google::protobuf::Closure* done) {
  api_service::process_typed_brpc_request(audio_generation_service_impl_.get(),
                                          controller,
                                          request,
                                          response,
                                          done,
                                          "AudioGeneration");
}

void DiTAPIService::AudioGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  api_service::process_http_request(
      audio_generation_service_impl_.get(),
      controller,
      request,
      response,
      done,
      "AudioGeneration",
      parse_generation_request<proto::AudioGenerationRequest>);
}

void DiTAPIService::VideoGeneration(
    ::google::protobuf::RpcController* controller,
    const proto::VideoGenerationRequest* request,
    proto::VideoGenerationResponse* response,
    ::google::protobuf::Closure* done) {
  api_service::process_typed_brpc_request(video_generation_service_impl_.get(),
                                          controller,
                                          request,
                                          response,
                                          done,
                                          "VideoGeneration");
}

void DiTAPIService::VideoGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  api_service::process_http_request(
      video_generation_service_impl_.get(),
      controller,
      request,
      response,
      done,
      "VideoGeneration",
      parse_generation_request<proto::VideoGenerationRequest>);
}

}  // namespace xllm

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

#include "api_service/api_service.h"

#include <brpc/callback.h>
#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <butil/iobuf.h>
#include <glog/logging.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/util/json_util.h>
#include <json2pb/json_to_pb.h>
#include <json2pb/pb_to_json.h>

#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "api_service/anthropic_request_utils.h"
#include "api_service/anthropic_service_impl.h"
#include "api_service/call.h"
#include "api_service/chat_json_parser.h"
#include "api_service/chat_request_decoder.h"
#include "api_service/chat_service_impl.h"
#include "api_service/completion_service_impl.h"
#include "api_service/control_service_impl.h"
#include "api_service/embedding_service_impl.h"
#include "api_service/models_service_impl.h"
#include "api_service/openai_http.h"
#include "api_service/openai_request.h"
#include "api_service/qwen3_rerank_service_impl.h"
#include "api_service/request_dispatch.h"
#include "api_service/request_id.h"
#include "api_service/rerank_service_impl.h"
#include "api_service/rpc_request_metrics.h"
#include "api_service/sample_service_impl.h"
#include "api_service/speech_to_text_service_impl.h"
#include "chat.pb.h"
#include "common.pb.h"
#include "completion.pb.h"
#include "core/common/constants.h"
#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/xservice_client.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/model_config.h"
#include "embedding.pb.h"
#include "models.pb.h"
namespace xllm {

namespace {
const char* kSampleNotSupportedError = "/v1/sample is only supported for LLM";

bool parse_control_http_request(brpc::Controller* controller,
                                google::protobuf::Message* request) {
  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBufAsZeroCopyInputStream input(controller->request_attachment());
  if (!json2pb::JsonToProtoMessage(&input, request, options, &error)) {
    controller->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return false;
  }
  return true;
}

template <typename Call>
std::shared_ptr<Call> process_json_request(RpcRequestGuard& guard,
                                           google::protobuf::Arena* arena,
                                           const std::string* body = nullptr) {
  auto* request =
      google::protobuf::Arena::CreateMessage<typename Call::ReqType>(arena);
  std::unique_ptr<typename Call::ReqType> owner(arena ? nullptr : request);
  if (body) {
    std::string error;
    json2pb::Json2PbOptions options;
    if (!json2pb::JsonToProtoMessage(*body, request, options, &error) ||
        !error.empty()) {
      api_service::write_openai_error(
          guard.controller(), StatusCode::INVALID_ARGUMENT, error);
      return nullptr;
    }
  } else if (!parse_control_http_request(guard.controller(), request)) {
    return nullptr;
  }
  owner.release();
  return make_http_call<Call>(guard, request);
}

void write_control_http_status(brpc::Controller* controller,
                               const Status& status) {
  // P2P operation failures return ok=false; a missing model fails the HTTP
  // call.
  if (status.code() == StatusCode::NOT_FOUND) {
    controller->SetFailed(status.message());
    return;
  }
  proto::Status response;
  response.set_ok(status.ok());
  json2pb::Pb2JsonOptions options;
  options.bytes_to_base64 = false;
  std::string error;
  butil::IOBufAsZeroCopyOutputStream output(&controller->response_attachment());
  if (!json2pb::ProtoMessageToJson(response, &output, options, &error)) {
    LOG(ERROR) << "proto to json failed: " << error;
  }
}

}  // namespace

APIService::~APIService() = default;

APIService::APIService(std::unique_ptr<Master> master)
    : master_manager_(std::move(master)),
      control_service_impl_(
          std::make_unique<ControlServiceImpl>(master_manager_)),
      default_model_(master_manager_.primary_master().options().model_id()) {
  models_service_impl_ = std::make_unique<ModelsServiceImpl>(master_manager_);
  if (::xllm::DistributedConfig::get_instance().node_rank() != 0) {
    return;
  }
  const auto& primary = master_manager_.primary_master();
  system_fingerprint_ = api_service::openai_system_fingerprint(
      primary.options(), primary.model_args());
  init_llm_services();
}

void APIService::init_llm_services() {
  auto* master = dynamic_cast<LLMMaster*>(&master_manager_.primary_master());
  if (!master) {
    return;
  }
  const bool multimodal = master->supports_multimodal();
  completion_service_impl_ =
      std::make_unique<CompletionServiceImpl>(master_manager_);
  sample_service_impl_ = std::make_unique<SampleServiceImpl>(master_manager_);
  chat_service_impl_ = std::make_unique<ChatServiceImpl>();
  if (multimodal) {
    mm_embedding_service_impl_ =
        std::make_unique<MMEmbeddingServiceImpl>(master);
    audio_transcription_service_impl_ =
        std::make_unique<SpeechToTextServiceImpl>(master,
                                                  SpeechToTextTask::TRANSCRIBE);
    audio_translation_service_impl_ = std::make_unique<SpeechToTextServiceImpl>(
        master, SpeechToTextTask::TRANSLATE);
    if (!master->options().uses_python_model()) {
      return;
    }
  }

  if (!multimodal || master->options().task_type() == "embed") {
    embedding_service_impl_ =
        std::make_unique<EmbeddingServiceImpl>(master_manager_);
  }
  if (ModelConfig::get_instance().enable_qwen3_reranker()) {
    rerank_service_impl_ =
        std::make_unique<Qwen3RerankServiceImpl>(master_manager_);
  } else {
    rerank_service_impl_ = std::make_unique<RerankServiceImpl>(master_manager_);
  }
}

void APIService::Completions(::google::protobuf::RpcController* controller,
                             const proto::CompletionRequest* request,
                             proto::CompletionResponse* response,
                             ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  if (!completion_service_impl_) {
    done_guard.controller()->SetFailed(
        "The model does not support completions.");
    return;
  }
  completion_service_impl_->process_request_from_service(*request);
}

void APIService::CompletionsHttp(::google::protobuf::RpcController* controller,
                                 const proto::HttpRequest* request,
                                 proto::HttpResponse* response,
                                 ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  api_service::ensure_http_x_request_id(ctrl);

  if (!completion_service_impl_) {
    api_service::write_openai_error(ctrl,
                                    StatusCode::INVALID_ARGUMENT,
                                    "The model does not support completions.");
    return;
  }

  std::string error_param;
  bool schema_error = false;
  auto [preprocess_status, processed_json] =
      api_service::normalize_openai_request(
          ctrl->request_attachment().to_string(),
          api_service::OpenAIEndpoint::COMPLETION,
          default_model_,
          &error_param,
          &schema_error);
  if (!preprocess_status.ok()) {
    api_service::write_openai_error(ctrl,
                                    preprocess_status.code(),
                                    preprocess_status.message(),
                                    error_param,
                                    schema_error);
    LOG(ERROR) << "completion prompt preprocessing failed: "
               << preprocess_status.message();
    return;
  }

  if (auto call = process_json_request<CompletionCall>(
          done_guard, nullptr, &processed_json)) {
    call->set_system_fingerprint(system_fingerprint_);
    completion_service_impl_->process_async(std::move(call));
  }
}

void APIService::Sample(::google::protobuf::RpcController* controller,
                        const proto::SampleRequest* request,
                        proto::SampleResponse* response,
                        ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  if (!sample_service_impl_) {
    ctrl->SetFailed(kSampleNotSupportedError);
    return;
  }

  Status status;
  if (!sample_service_impl_->process_request(*request, response, &status)) {
    ctrl->SetFailed(status.message());
    LOG(ERROR) << "sample request failed: " << status.message();
  }
}

void APIService::SampleHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  api_service::ensure_http_x_request_id(ctrl);
  if (!sample_service_impl_) {
    ctrl->SetFailed(kSampleNotSupportedError);
    return;
  }

  if (auto call =
          process_json_request<SampleCall>(done_guard, response->GetArena())) {
    sample_service_impl_->process_async(std::move(call));
  }
}

namespace {

template <typename ChatCall>
void chat_completions_http_impl(ChatServiceImpl& service,
                                RpcRequestGuard& guard,
                                std::string normalized,
                                LLMMaster* master,
                                const std::string& system_fingerprint) {
  auto* ctrl = guard.controller();
  using Parser = std::conditional_t<std::is_same_v<ChatCall, MMChatCall>,
                                    MultimodalChatJsonParser,
                                    TextChatJsonParser>;
  auto [preprocess_status, processed_json] =
      Parser{}.preprocess(std::move(normalized));
  if (!preprocess_status.ok()) {
    api_service::write_openai_error(
        ctrl, preprocess_status.code(), preprocess_status.message());
    LOG(ERROR) << "Complex message preprocessing failed: "
               << preprocess_status.message();
    return;
  }

  auto request_owner = std::make_unique<typename ChatCall::ReqType>();
  auto* req_pb = request_owner.get();
  const Status status = decode_chat_request(std::move(processed_json), req_pb);
  if (!status.ok()) {
    api_service::write_openai_error(ctrl, status.code(), status.message());
    LOG(ERROR) << "parse json to proto failed: " << status.message();
    return;
  }

  auto call = make_http_call<ChatCall>(guard, request_owner.release());
  if (req_pb->has_routing() || req_pb->has_source_xservice_addr() ||
      req_pb->has_service_request_id()) {
    if constexpr (std::is_same_v<ChatCall, MMChatCall>) {
      if (ctrl->request_protocol() != brpc::PROTOCOL_BAIDU_STD) {
        call->finish_with_error(StatusCode::INVALID_ARGUMENT,
                                "P/D routing fields require a service RPC.");
        return;
      }
    }
    if (req_pb->routing().decode_name().empty() ||
        !XServiceClient::get_instance()->is_registered_service(
            req_pb->source_xservice_addr()) ||
        req_pb->service_request_id().empty()) {
      call->finish_with_error(StatusCode::INVALID_ARGUMENT,
                              "P/D routing requires a Decode instance, a "
                              "registered gateway and a service request ID.");
      return;
    }
  }
  call->set_system_fingerprint(system_fingerprint);
  if constexpr (!std::is_same_v<ChatCall, MMChatCall>) {
    if (req_pb->tools_size() > 0 &&
        master->model_args()->model_type() == "glm_loop") {
      service.process_http(
          std::move(call), master, ctrl->request_attachment().to_string());
      return;
    }
  }
  service.process_http(std::move(call), master);
}

}  // namespace

void APIService::ChatCompletions(::google::protobuf::RpcController* controller,
                                 const proto::ChatRequest* request,
                                 proto::ChatResponse* response,
                                 ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();

  if (!XServiceClient::get_instance()->is_registered_service(
          request->source_xservice_addr())) {
    ctrl->SetFailed("A service chat request requires a registered gateway.");
    return;
  }
  if (!chat_service_impl_) {
    ctrl->SetFailed("The model does not support chat completions.");
    return;
  }
  chat_service_impl_->process_request_from_service(
      *request, master_manager_.find_llm_master(request->model()));
}

void APIService::ChatCompletionsHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  api_service::ensure_http_x_request_id(ctrl);

  if (!chat_service_impl_) {
    api_service::write_openai_error(
        ctrl,
        StatusCode::INVALID_ARGUMENT,
        "The model does not support chat completions.");
    LOG(ERROR) << "No chat completions handler registered";
    return;
  }
  auto [body_status, attachment] = api_service::openai_request_body(*ctrl);
  if (!body_status.ok()) {
    api_service::write_openai_error(
        ctrl, body_status.code(), body_status.message());
    return;
  }
  const bool has_binary_payload =
      attachment.size() < ctrl->request_attachment().size();
  std::string model;
  std::string error_param;
  bool schema_error = false;
  auto [normalization_status, normalized] =
      api_service::normalize_openai_request(std::move(attachment),
                                            api_service::OpenAIEndpoint::CHAT,
                                            default_model_,
                                            &error_param,
                                            &schema_error,
                                            &model);
  if (!normalization_status.ok()) {
    api_service::write_openai_error(ctrl,
                                    normalization_status.code(),
                                    normalization_status.message(),
                                    error_param,
                                    schema_error);
    return;
  }

  auto* master = master_manager_.find_llm_master(model);
  if (!master) {
    api_service::write_openai_error(ctrl,
                                    StatusCode::NOT_FOUND,
                                    "The model `" + model + "` does not exist.",
                                    "model");
    return;
  }
  if (master->supports_multimodal()) {
    chat_completions_http_impl<MMChatCall>(*chat_service_impl_,
                                           done_guard,
                                           std::move(normalized),
                                           master,
                                           system_fingerprint_);
    return;
  }
  if (has_binary_payload) {
    api_service::write_openai_error(
        ctrl,
        StatusCode::INVALID_ARGUMENT,
        "A text model cannot accept a binary payload.");
    return;
  }
  chat_completions_http_impl<ChatCall>(*chat_service_impl_,
                                       done_guard,
                                       std::move(normalized),
                                       master,
                                       system_fingerprint_);
}

void APIService::Embeddings(::google::protobuf::RpcController* controller,
                            const proto::EmbeddingRequest* request,
                            proto::EmbeddingResponse* response,
                            ::google::protobuf::Closure* done) {
  process_typed_brpc_request<EmbeddingCall>(
      embedding_service_impl_, controller, request, response, done);
}

void APIService::EmbeddingsHttp(::google::protobuf::RpcController* controller,
                                const proto::HttpRequest* request,
                                proto::HttpResponse* response,
                                ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  api_service::ensure_http_x_request_id(ctrl);
  if (!embedding_service_impl_ && !mm_embedding_service_impl_) {
    api_service::write_openai_error(ctrl,
                                    StatusCode::INVALID_ARGUMENT,
                                    "The model does not support embeddings.");
    return;
  }

  auto [body_status, attachment] = api_service::openai_request_body(
      *ctrl, /*binary_input=*/mm_embedding_service_impl_ != nullptr);
  if (!body_status.ok()) {
    api_service::write_openai_error(
        ctrl, body_status.code(), body_status.message());
    return;
  }
  const bool has_binary_suffix =
      attachment.size() != ctrl->request_attachment().size();
  bool multimodal = !embedding_service_impl_;
  std::optional<nlohmann::json> parsed_body;
  if (embedding_service_impl_ && mm_embedding_service_impl_) {
    auto [parse_status, json] = api_service::parse_openai_request(attachment);
    multimodal =
        json.contains(/*key=*/"messages") && !json.contains(/*key=*/"input");
    if (multimodal || !has_binary_suffix) {
      if (!parse_status.ok()) {
        api_service::write_openai_error(ctrl,
                                        parse_status.code(),
                                        parse_status.message(),
                                        /*param=*/"",
                                        /*schema_error=*/true);
        return;
      }
      parsed_body.emplace(std::move(json));
    }
  }
  if (!multimodal && has_binary_suffix) {
    attachment = ctrl->request_attachment().to_string();
  }
  const auto endpoint = multimodal ? api_service::OpenAIEndpoint::MM_EMBEDDING
                                   : api_service::OpenAIEndpoint::EMBEDDING;
  std::string error_param;
  bool schema_error = false;
  auto [status, body] =
      parsed_body.has_value()
          ? api_service::normalize_openai_json(std::move(*parsed_body),
                                               endpoint,
                                               default_model_,
                                               &error_param,
                                               &schema_error)
          : api_service::normalize_openai_request(std::move(attachment),
                                                  endpoint,
                                                  default_model_,
                                                  &error_param,
                                                  &schema_error);
  if (!status.ok()) {
    api_service::write_openai_error(
        ctrl, status.code(), status.message(), error_param, schema_error);
    return;
  }
  auto* arena = response->GetArena();
  if (multimodal) {
    if (auto call =
            process_json_request<MMEmbeddingCall>(done_guard, arena, &body)) {
      mm_embedding_service_impl_->process_async(std::move(call));
    }
  } else if (auto call = process_json_request<EmbeddingCall>(
                 done_guard, arena, &body)) {
    embedding_service_impl_->process_async(std::move(call));
  }
}

void APIService::AudioTranscription(
    ::google::protobuf::RpcController* controller,
    const proto::SpeechToTextRequest* request,
    proto::SpeechToTextResponse* response,
    ::google::protobuf::Closure* done) {
  process_typed_brpc_request<SpeechToTextCall>(
      audio_transcription_service_impl_, controller, request, response, done);
}

void APIService::AudioTranscriptionHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest*,
    proto::HttpResponse*,
    ::google::protobuf::Closure* done) {
  SpeechToTextServiceImpl::process_http_request(
      audio_transcription_service_impl_.get(),
      controller,
      done,
      "AudioTranscription");
}

void APIService::AudioTranslation(::google::protobuf::RpcController* controller,
                                  const proto::SpeechToTextRequest* request,
                                  proto::SpeechToTextResponse* response,
                                  ::google::protobuf::Closure* done) {
  process_typed_brpc_request<SpeechToTextCall>(
      audio_translation_service_impl_, controller, request, response, done);
}

void APIService::AudioTranslationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest*,
    proto::HttpResponse*,
    ::google::protobuf::Closure* done) {
  SpeechToTextServiceImpl::process_http_request(
      audio_translation_service_impl_.get(),
      controller,
      done,
      "AudioTranslation");
}

void APIService::Rerank(::google::protobuf::RpcController* controller,
                        const proto::RerankRequest* request,
                        proto::RerankResponse* response,
                        ::google::protobuf::Closure* done) {
  process_typed_brpc_request<RerankCall>(
      rerank_service_impl_, controller, request, response, done);
}

void APIService::RerankHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  api_service::ensure_http_x_request_id(ctrl);
  if (!rerank_service_impl_) {
    ctrl->SetFailed("Rerank service is not available on this server");
    return;
  }
  if (auto call =
          process_json_request<RerankCall>(done_guard, response->GetArena())) {
    rerank_service_impl_->process_async(std::move(call));
  }
}

void APIService::Models(::google::protobuf::RpcController* controller,
                        const proto::ModelListRequest* request,
                        proto::ModelListResponse* response,
                        ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  models_service_impl_->list_models(response);
}

void APIService::ModelsHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  auto* ctrl = done_guard.controller();
  ctrl->http_response().set_content_type("application/json");
  api_service::ensure_http_x_request_id(ctrl);
  auto arena = response->GetArena();
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::ModelListResponse>(arena);
  std::unique_ptr<proto::ModelListResponse> owner(arena ? nullptr : resp_pb);
  models_service_impl_->list_models(resp_pb);
  ctrl->response_attachment().append(
      api_service::openai_models_json(*resp_pb).dump());
}

void APIService::ModelVersionsHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  RpcRequestGuard done_guard(controller, done);
  done_guard.controller()->response_attachment().append(
      models_service_impl_->list_model_versions());
}

namespace {

void anthropic_http_error(brpc::Controller* ctrl,
                          int32_t status,
                          const std::string& type,
                          const std::string& message) {
  ctrl->http_response().set_status_code(status);
  ctrl->http_response().set_content_type("application/json");
  ctrl->response_attachment().clear();
  ctrl->response_attachment().append(
      nlohmann::json({{"type", "error"},
                      {"error", {{"type", type}, {"message", message}}}})
          .dump());
}

void handle_anthropic_messages(const MasterManager& master_manager,
                               RpcRequestGuard guard,
                               bool count_tokens) {
  auto* ctrl = guard.controller();
  api_service::ensure_http_x_request_id(ctrl);
  if (ctrl->http_request().method() != brpc::HTTP_METHOD_POST) {
    ctrl->http_response().set_status_code(405);
    ctrl->http_response().set_content_type("application/json");
    ctrl->http_response().SetHeader("Allow", "POST");
    ctrl->response_attachment().append(R"({"detail":"Method Not Allowed"})");
    return;
  }
  const std::string& content_type = ctrl->http_request().content_type();
  std::string media_type = content_type.substr(0, content_type.find(';'));
  std::transform(media_type.begin(),
                 media_type.end(),
                 media_type.begin(),
                 [](unsigned char value) { return std::tolower(value); });
  if (media_type != "application/json") {
    api_service::write_openai_error(
        ctrl,
        StatusCode::INVALID_ARGUMENT,
        "Unsupported Media Type: Only 'application/json' is allowed",
        "",
        /*schema_error=*/true);
    return;
  }
  if (DistributedConfig::get_instance().node_rank() != 0 ||
      !dynamic_cast<LLMMaster*>(&master_manager.primary_master())) {
    anthropic_http_error(
        ctrl,
        501,
        "NotImplementedError",
        "Anthropic messages API is only supported for LLM engine");
    return;
  }
  auto [preprocess_status, processed_json] =
      ChatJsonParser::anthropic().preprocess(
          ctrl->request_attachment().to_string());
  if (!preprocess_status.ok()) {
    api_service::write_openai_error(ctrl,
                                    StatusCode::INVALID_ARGUMENT,
                                    preprocess_status.message(),
                                    "",
                                    /*schema_error=*/true);
    return;
  }
  proto::AnthropicMessagesRequest parsed_request;
  const Status status = api_service::parse_anthropic_request(
      processed_json, count_tokens, parsed_request);
  if (!status.ok()) {
    api_service::write_openai_error(ctrl,
                                    StatusCode::INVALID_ARGUMENT,
                                    status.message(),
                                    "",
                                    /*schema_error=*/true);
    return;
  }
  Status validation =
      api_service::validate_anthropic_request(parsed_request, count_tokens);
  if (!validation.ok()) {
    api_service::write_openai_error(ctrl,
                                    StatusCode::INVALID_ARGUMENT,
                                    validation.message(),
                                    "",
                                    /*schema_error=*/true);
    return;
  }
  auto* master = master_manager.find_llm_master(parsed_request.model());
  if (!master) {
    anthropic_http_error(
        ctrl,
        404,
        "NotFoundError",
        "The model `" + parsed_request.model() + "` does not exist.");
    return;
  }
  const Status backend = api_service::validate_anthropic_backend(
      parsed_request,
      count_tokens,
      master->supports_image_input(),
      master->options().limit_image_per_prompt());
  if (!backend.ok()) {
    const bool internal = backend.code() == StatusCode::UNKNOWN;
    anthropic_http_error(ctrl,
                         internal ? 500 : 400,
                         internal ? "internal_error" : "BadRequestError",
                         backend.message());
    return;
  }
  auto request = std::make_unique<proto::AnthropicMessagesRequest>(
      std::move(parsed_request));
  auto call = make_http_call<AnthropicCall>(guard, request.release());
  if (count_tokens) {
    AnthropicServiceImpl::count_tokens(std::move(call), master);
  } else {
    AnthropicServiceImpl::process_async(std::move(call), master);
  }
}

}  // namespace

void APIService::AnthropicMessagesHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  handle_anthropic_messages(master_manager_,
                            {controller, done},
                            /*count_tokens=*/false);
}

void APIService::AnthropicCountTokensHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  handle_anthropic_messages(master_manager_,
                            {controller, done},
                            /*count_tokens=*/true);
}

void APIService::ForkMaster(::google::protobuf::RpcController* controller,
                            const proto::MasterInfos* request,
                            proto::Status* response,
                            ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  const Status status = control_service_impl_->fork_master(*request);
  response->set_ok(status.ok());
  if (!status.ok()) {
    static_cast<brpc::Controller*>(controller)->SetFailed(status.message());
  }
}

void APIService::ForkMasterHttp(::google::protobuf::RpcController* controller,
                                const proto::HttpRequest* request,
                                proto::HttpResponse* response,
                                ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  proto::MasterInfos parsed_request;
  if (!parse_control_http_request(ctrl, &parsed_request)) {
    return;
  }
  const Status status = control_service_impl_->fork_master(parsed_request);
  if (!status.ok()) {
    ctrl->SetFailed(status.message());
  }
}

void APIService::Sleep(::google::protobuf::RpcController* controller,
                       const proto::MasterInfos* request,
                       proto::Status* response,
                       ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  const Status status = control_service_impl_->sleep(*request);
  response->set_ok(status.ok());
  if (!status.ok()) {
    static_cast<brpc::Controller*>(controller)->SetFailed(status.message());
  }
}

void APIService::SleepHttp(::google::protobuf::RpcController* controller,
                           const proto::HttpRequest* request,
                           proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  proto::MasterInfos parsed_request;
  if (!parse_control_http_request(ctrl, &parsed_request)) {
    return;
  }
  const Status status = control_service_impl_->sleep(parsed_request);
  if (!status.ok()) {
    ctrl->SetFailed(status.message());
  }
}

void APIService::Wakeup(::google::protobuf::RpcController* controller,
                        const proto::MasterInfos* request,
                        proto::Status* response,
                        ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  const Status status = control_service_impl_->wakeup(*request);
  response->set_ok(status.ok());
  if (!status.ok()) {
    static_cast<brpc::Controller*>(controller)->SetFailed(status.message());
  }
}

void APIService::WakeupHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  proto::MasterInfos parsed_request;
  if (!parse_control_http_request(ctrl, &parsed_request)) {
    return;
  }
  const Status status = control_service_impl_->wakeup(parsed_request);
  if (!status.ok()) {
    ctrl->SetFailed(status.message());
  }
}

void APIService::StartProfileHttp(::google::protobuf::RpcController* controller,
                                  const proto::HttpRequest* request,
                                  proto::HttpResponse* response,
                                  ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  const Status status = master_manager_.start_profile();
  if (!status.ok()) {
    ctrl->SetFailed(status.message());
  }
}

void APIService::StopProfileHttp(::google::protobuf::RpcController* controller,
                                 const proto::HttpRequest* request,
                                 proto::HttpResponse* response,
                                 ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  const Status status = master_manager_.stop_profile();
  if (!status.ok()) {
    ctrl->SetFailed(status.message());
  }
}

void APIService::LinkP2P(::google::protobuf::RpcController* controller,
                         const proto::P2PLinkRequest* request,
                         proto::Status* response,
                         ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  const Status status = control_service_impl_->link_p2p(*request);
  response->set_ok(status.ok());
}

void APIService::LinkP2PHttp(::google::protobuf::RpcController* controller,
                             const proto::HttpRequest* request,
                             proto::HttpResponse* response,
                             ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  proto::P2PLinkRequest parsed_request;
  if (!parse_control_http_request(ctrl, &parsed_request)) {
    return;
  }
  const Status status = control_service_impl_->link_p2p(parsed_request);
  write_control_http_status(ctrl, status);
}

void APIService::UnlinkP2P(::google::protobuf::RpcController* controller,
                           const proto::P2PLinkRequest* request,
                           proto::Status* response,
                           ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  const Status status = control_service_impl_->unlink_p2p(*request);
  response->set_ok(status.ok());
}

void APIService::UnlinkP2PHttp(::google::protobuf::RpcController* controller,
                               const proto::HttpRequest* request,
                               proto::HttpResponse* response,
                               ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  auto* ctrl = static_cast<brpc::Controller*>(controller);
  proto::P2PLinkRequest parsed_request;
  if (!parse_control_http_request(ctrl, &parsed_request)) {
    return;
  }
  const Status status = control_service_impl_->unlink_p2p(parsed_request);
  write_control_http_status(ctrl, status);
}

}  // namespace xllm

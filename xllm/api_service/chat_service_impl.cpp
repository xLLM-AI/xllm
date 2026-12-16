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

#include "api_service/chat_service_impl.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "api_service/chat_response_builder.h"
#include "api_service/chat_struct_spans.h"
#include "api_service/mm_service_utils.h"
#include "api_service/openai_json.h"
#include "api_service/response_usage.h"
#include "api_service/stream_output_parser.h"
#include "core/common/macros.h"
#include "core/common/types.h"
#include "core/disaggregation/pd_response.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/master_manager.h"
#include "core/distributed_runtime/xservice_client.h"
#include "core/framework/request/request_params.h"

namespace xllm {
namespace {

template <typename ChatCall>
bool send_delta_to_client_brpc(
    const std::shared_ptr<ChatCall>& call,
    bool include_usage,
    std::unordered_set<size_t>* first_message_sent,
    const std::string& request_id,
    int64_t created_time,
    const std::string& model,
    const RequestOutput& output,
    std::shared_ptr<StreamOutputParser> parser = nullptr) {
  if (output.usage.has_value()) {
    proto::Usage usage;
    api_service::set_proto_usage(&usage, output.usage.value());
    call->set_stream_usage(usage);
  }
  const bool written = api_service::build_chat_delta(
      call->response(),
      include_usage,
      first_message_sent,
      request_id,
      created_time,
      model,
      output,
      std::move(parser),
      [&call](proto::ChatResponse& frame) { return call->write(frame); });
  if (!written) {
    return false;
  }
  if (output.finished || output.cancelled) {
    call->response().Clear();
    return call->finish();
  }
  return true;
}

template <typename ChatCall>
bool send_result_to_client_brpc(const std::shared_ptr<ChatCall>& call,
                                const std::string& request_id,
                                int64_t created_time,
                                const std::string& model,
                                const RequestOutput& output,
                                const std::string& tool_parser = "",
                                const std::string& reasoning_parser = "",
                                bool force_reasoning = false,
                                const std::vector<JsonTool>& tools = {}) {
  api_service::build_chat_result(call->response(),
                                 request_id,
                                 created_time,
                                 model,
                                 output,
                                 tool_parser,
                                 reasoning_parser,
                                 force_reasoning,
                                 tools);
  return call->write_and_finish(call->response());
}

OutputCallback make_service_chat_callback(
    std::shared_ptr<LLMMaster> master,
    const std::string& service_request_id,
    const std::string& target_xservice_addr,
    bool stream) {
  return [master = std::move(master),
          service_request_id,
          target_xservice_addr,
          stream](RequestOutput output) {
    // Validation failures may contain only a Status. Bind their owner here too.
    output.service_request_id = service_request_id;
    output.target_xservice_addr = target_xservice_addr;
    output.log_request_status();
    output.stream = stream;
    const auto results = XServiceClient::get_instance()->generations({output});
    return results.size() == 1 && results.front();
  };
}

bool has_tool_call_parser(const Options& options) {
  return options.tool_call_parser() && !options.tool_call_parser()->empty();
}

// A forked model must stay alive until its last response has been delivered.
template <typename CallType>
OutputCallback make_http_chat_callback(const std::shared_ptr<CallType>& call,
                                       const RequestParams& params,
                                       std::shared_ptr<LLMMaster> master) {
  const auto& options = master->options();
  const auto& request = call->request();
  const std::string tool_call_parser_format =
      options.tool_call_parser().value_or("");
  const std::string reasoning_parser_format =
      options.reasoning_parser().value_or("");
  const bool is_force_reasoning = api_service::get_enable_thinking_from_request(
      params.chat_template_kwargs, reasoning_parser_format);
  std::shared_ptr<StreamOutputParser> stream_parser;
  if (params.streaming &&
      (!tool_call_parser_format.empty() || !reasoning_parser_format.empty())) {
    stream_parser =
        std::make_shared<StreamOutputParser>(params.tools,
                                             tool_call_parser_format,
                                             reasoning_parser_format,
                                             is_force_reasoning);
  }

  return [call,
          master = std::move(master),
          model = request.model(),
          stream = params.streaming,
          include_usage = request.stream_options().include_usage(),
          first_message_sent = std::unordered_set<size_t>(),
          request_id = params.request_id,
          created_time = absl::ToUnixSeconds(absl::Now()),
          json_tools = params.tools,
          tool_call_parser_format,
          reasoning_parser_format,
          is_force_reasoning,
          stream_parser = std::move(stream_parser)](
             const RequestOutput& req_output) mutable -> bool {
    req_output.log_request_status();
    if (req_output.status.has_value()) {
      const auto& status = req_output.status.value();
      if (!status.ok()) {
        return call->finish_with_error(status.code(), status.message());
      }
    }

    if (stream) {
      return send_delta_to_client_brpc(call,
                                       include_usage,
                                       &first_message_sent,
                                       request_id,
                                       created_time,
                                       model,
                                       req_output,
                                       stream_parser);
    }
    return send_result_to_client_brpc(call,
                                      request_id,
                                      created_time,
                                      model,
                                      req_output,
                                      tool_call_parser_format,
                                      reasoning_parser_format,
                                      is_force_reasoning,
                                      json_tools);
  };
}

}  // namespace

ChatServiceImpl::ChatServiceImpl(std::shared_ptr<MasterManager> master_manager)
    : master_manager_(std::move(master_manager)) {
  CHECK(master_manager_ != nullptr);
}

void ChatServiceImpl::process_async_rpc_impl(
    const proto::ChatRequest* request) {
  process_request_from_service(
      *request, master_manager_->find_llm_master(request->model()));
}

void ChatServiceImpl::process_request_from_service(
    const proto::ChatRequest& rpc_request,
    std::shared_ptr<LLMMaster> master,
    const std::string& x_request_id,
    const std::string& x_request_time) {
  const auto& service_request_id = rpc_request.service_request_id();
  const auto& target_xservice_addr = rpc_request.source_xservice_addr();
  auto callback = make_service_chat_callback(
      master, service_request_id, target_xservice_addr, rpc_request.stream());
  if (!master) {
    CALLBACK_WITH_ERROR(StatusCode::UNKNOWN,
                        "Model not supported",
                        service_request_id,
                        target_xservice_addr);
    return;
  }
  if (rpc_request.has_routing() &&
      (!master->options().enable_disagg_pd() ||
       rpc_request.routing().decode_name().empty() ||
       rpc_request.token_ids().empty())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "PD service requests require PD mode, a Decode route "
                        "and prompt token IDs",
                        service_request_id,
                        target_xservice_addr);
    return;
  }

  // Check if the request is being rate-limited.
  const Status admission = master->get_rate_limiter()->acquire();
  if (!admission.ok()) {
    CALLBACK_WITH_ERROR(admission.code(),
                        admission.message(),
                        service_request_id,
                        target_xservice_addr);
    return;
  }

  RequestParams request_params(rpc_request,
                               x_request_id,
                               x_request_time,
                               has_tool_call_parser(master->options()));
  if (master->options().tool_call_parser().value_or("") == "kimi_k3") {
    request_params.skip_special_tokens = false;
  }
  if (!rpc_request.has_routing()) {
    request_params.response_formatter = make_service_output_formatter(
        request_params,
        master->options().tool_call_parser().value_or(""),
        master->options().reasoning_parser().value_or(""),
        api_service::openai_system_fingerprint(master->options(),
                                               master->model_args()));
  }
  std::optional<std::vector<int32_t>> prompt_tokens;
  if (rpc_request.has_routing()) {
    request_params.decode_address = rpc_request.routing().decode_name();
  }
  if (!rpc_request.token_ids().empty()) {
    prompt_tokens.emplace(rpc_request.token_ids().begin(),
                          rpc_request.token_ids().end());
    // JSON grammar selection needs the template's reasoning mode. Other
    // pretokenized requests can bypass the chat template entirely.
    if (request_params.response_format != ResponseFormatType::JSON_OBJECT ||
        rpc_request.messages().empty()) {
      master->handle_request(std::string{},
                             std::move(prompt_tokens),
                             std::move(request_params),
                             std::nullopt,
                             std::move(callback));
      return;
    }
  }
  master->handle_request(mm_service_utils::build_text_messages(rpc_request),
                         std::move(prompt_tokens),
                         std::move(request_params),
                         std::nullopt,
                         std::move(callback));
}

void ChatServiceImpl::process_http(std::shared_ptr<ChatCall> call,
                                   std::shared_ptr<LLMMaster> master,
                                   std::string_view raw_body) {
  const auto& request = call->request();
  if (request.has_routing()) {
    process_request_from_service(request,
                                 std::move(master),
                                 call->get_x_request_id(),
                                 call->get_x_request_time());
    call->accept_async();
    return;
  }
  const Status admission = master->get_rate_limiter()->acquire();
  if (!admission.ok()) {
    call->finish_with_error(admission.code(), admission.message());
    return;
  }
  RequestParams params(request,
                       call->get_x_request_id(),
                       call->get_x_request_time(),
                       has_tool_call_parser(master->options()));
  if (master->options().tool_call_parser().value_or("") == "kimi_k3") {
    params.skip_special_tokens = false;
  }
  auto callback = make_http_chat_callback(call, params, master);
  // Keep the parser's protobuf tools. Only rendering needs the original
  // JSON key order and integer types lost in protobuf Struct.
  if (!raw_body.empty() && params.tools.size() == request.tools_size()) {
    if (const auto spans = locate_chat_struct_members(raw_body)) {
      for (const auto& [index, span] : spans->tool_parameters) {
        if (index >= params.tools.size()) {
          continue;
        }
        auto schema = nlohmann::ordered_json::parse(
            raw_body.substr(span.begin, span.end - span.begin), nullptr, false);
        if (schema.is_object()) {
          params.tools[index].function.parameters = std::move(schema);
        }
      }
    }
  }
  master->handle_request(mm_service_utils::build_text_messages(request),
                         /*tokens=*/std::nullopt,
                         std::move(params),
                         call.get(),
                         std::move(callback));
}

void ChatServiceImpl::process_http(std::shared_ptr<MMChatCall> call,
                                   std::shared_ptr<LLMMaster> master) {
  const auto& request = call->request();
  if (request.has_routing() &&
      (!master->options().enable_disagg_pd() ||
       !master->options().instance_role().can_serve_prefill())) {
    call->finish_with_error(StatusCode::INVALID_ARGUMENT,
                            "A routed image chat requires a Prefill instance.");
    return;
  }
  const Status admission = master->get_rate_limiter()->acquire();
  if (!admission.ok()) {
    call->finish_with_error(admission.code(), admission.message());
    return;
  }
  std::vector<Message> messages;
  if (!mm_service_utils::build_messages(
          request.messages(), messages, call, master->get_image_limit())) {
    master->get_rate_limiter()->decrease_one_request();
    return;
  }

  RequestParams params(request,
                       call->get_x_request_id(),
                       call->get_x_request_time(),
                       has_tool_call_parser(master->options()));
  if (master->options().tool_call_parser().value_or("") == "kimi_k3") {
    params.skip_special_tokens = false;
  }
  MMInput mm_input(call->take_request_payload());
  if (request.has_routing()) {
    params.decode_address = request.routing().decode_name();
    auto callback = make_service_chat_callback(master,
                                               request.service_request_id(),
                                               request.source_xservice_addr(),
                                               request.stream());
    // The service RPC ends at admission. Its Call cannot own this request.
    master->handle_request(std::move(messages),
                           /*prompt_tokens=*/std::nullopt,
                           std::move(params),
                           std::move(mm_input),
                           /*call=*/std::nullopt,
                           std::move(callback));
    call->accept_async();
    return;
  }
  auto callback = make_http_chat_callback(call, params, master);
  master->handle_request(std::move(messages),
                         /*prompt_tokens=*/std::nullopt,
                         std::move(params),
                         std::move(mm_input),
                         call.get(),
                         std::move(callback));
}

}  // namespace xllm

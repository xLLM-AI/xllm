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

#include "common/call_data.h"

#include <nlohmann/json.hpp>
#include <string>

#include "api_service/openai_generation_json.h"

namespace xllm_service {
std::pair<int32_t, std::string> serialize_http_error(const llm::Status& status,
                                                     bool anthropic) {
  CHECK(!status.ok());
  int32_t http_status = 500;
  const char* error_type = "server_error";
  switch (status.code()) {
    case llm::StatusCode::INVALID_ARGUMENT:
      http_status = 400;
      error_type = "invalid_request_error";
      break;
    case llm::StatusCode::RESOURCE_EXHAUSTED:
    case llm::StatusCode::RATE_LIMITED:
      http_status = 429;
      error_type = "rate_limit_error";
      break;
    case llm::StatusCode::NOT_FOUND:
      http_status = 404;
      error_type = "not_found_error";
      break;
    case llm::StatusCode::UNAUTHENTICATED:
      http_status = 401;
      error_type = "authentication_error";
      break;
    case llm::StatusCode::UNAVAILABLE:
      http_status = 503;
      break;
    case llm::StatusCode::DEADLINE_EXCEEDED:
      http_status = 504;
      break;
    case llm::StatusCode::UNIMPLEMENTED:
      http_status = 501;
      break;
    case llm::StatusCode::CANCELLED:
      http_status = 499;
      break;
    default:
      break;
  }
  nlohmann::json response = {
      {"error", {{"message", status.message()}, {"type", error_type}}}};
  if (anthropic) {
    response["type"] = "error";
    if (http_status >= 500) {
      response["error"]["type"] = "api_error";
    }
  } else {
    response["error"]["param"] = nullptr;
    response["error"]["code"] = http_status;
  }
  return {http_status, response.dump()};
}

bool ChatCallData::write_and_finish(
    const ::xllm::proto::ChatResponse& response) {
  return Base::write_and_finish(xllm::api_service::serialize_openai_response(
      request(),
      response,
      response.usage(),
      response.system_fingerprint(),
      /*delta=*/false,
      /*include_token_ids=*/true));
}

bool ChatCallData::write(const ::xllm::proto::ChatResponse& response) {
  const std::string json = xllm::api_service::serialize_openai_response(
      request(),
      response,
      response.usage(),
      response.system_fingerprint(),
      /*delta=*/true,
      /*include_token_ids=*/true);
  return Base::write("data: " + json + "\n\n");
}

}  // namespace xllm_service

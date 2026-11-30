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

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string>
#include <type_traits>

#include "chat.pb.h"
#include "completion.pb.h"

namespace xllm::api_service {

nlohmann::json openai_response_json(const proto::ChatResponse& response,
                                    bool named_tool_choice = false,
                                    bool required_tool_choice = false,
                                    bool include_token_ids = false);
nlohmann::json openai_response_json(const proto::CompletionResponse& response,
                                    bool stream = false);
nlohmann::json openai_usage_json(const proto::Usage& usage, bool stream = true);

template <typename Response>
bool include_openai_fingerprint(const Response& response,
                                bool stream,
                                bool include_usage) {
  if (!stream) {
    return true;
  }
  if (include_usage) {
    return response.choices().empty() && response.has_usage();
  }
  return std::any_of(
      response.choices().begin(),
      response.choices().end(),
      [](const auto& choice) { return choice.has_finish_reason(); });
}

// Shared JSON encoding for connection responses and asynchronous service
// results.
template <typename Request, typename Response>
std::string serialize_openai_response(const Request& request,
                                      const Response& response,
                                      const proto::Usage& stream_usage,
                                      const std::string& fingerprint,
                                      bool delta,
                                      bool include_token_ids = false) {
  nlohmann::json json;
  if constexpr (std::is_same_v<Response, proto::ChatResponse>) {
    const std::string& choice = request.tool_choice();
    const bool named = !choice.empty() && choice != "none" &&
                       choice != "auto" && choice != "required";
    json = openai_response_json(
        response, named, choice == "required", include_token_ids);
  } else {
    static_assert(std::is_same_v<Response, proto::CompletionResponse>);
    json = openai_response_json(response, request.stream());
  }
  const auto& options = request.stream_options();
  if (!fingerprint.empty() &&
      include_openai_fingerprint(
          response, request.stream(), options.include_usage())) {
    json["system_fingerprint"] = fingerprint;
  }
  if (delta && options.include_usage() && options.continuous_usage_stats() &&
      !response.has_usage()) {
    json["usage"] = openai_usage_json(stream_usage);
  }
  return json.dump(-1,
                   ' ',
                   /*ensure_ascii=*/false,
                   nlohmann::json::error_handler_t::replace);
}

}  // namespace xllm::api_service

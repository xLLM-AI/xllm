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

#include "function_call/deepseekv3_detector.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <string_view>

namespace xllm {
namespace function_call {
namespace {
constexpr std::string_view kCallBegin = "<｜tool▁call▁begin｜>";
constexpr std::string_view kCallEnd = "<｜tool▁call▁end｜>";
constexpr std::string_view kJson = "```json";
constexpr std::string_view kFence = "\n```";
}  // namespace

DeepSeekV3Detector::DeepSeekV3Detector() {
  bot_token_ = "<｜tool▁calls▁begin｜>";
  eot_token_ = "<｜tool▁calls▁end｜>";
}

std::optional<std::pair<std::string_view, std::string_view>>
DeepSeekV3Detector::take_call(std::string_view& text,
                              const std::vector<JsonTool>& tools) {
  constexpr std::string_view sep = "<｜tool▁sep｜>";
  if (!take_until(text, kCallBegin) || !take_until(text, sep)) {
    return std::nullopt;
  }
  const auto header = take_until(text, kJson);
  if (!header) {
    return std::nullopt;
  }
  const auto arguments = take_until(text, kFence);
  if (!arguments) {
    return std::nullopt;
  }
  auto name = trim_whitespace(*header);
  if (std::ranges::none_of(tools, [name](const auto& tool) {
        return tool.function.name == name;
      })) {
    name = {};
  }
  return std::pair{name, trim_whitespace(*arguments)};
}

StreamingParseResult DeepSeekV3Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  std::string_view rest(text);
  const auto prefix = take_until(rest, bot_token_);
  StreamingParseResult result{
      std::string(trim_whitespace(prefix.value_or(text)))};
  if (!prefix) {
    return result;
  }
  while (auto body = take_until(rest, kCallEnd)) {
    auto call = take_call(*body, tools);
    if (!call || call->first.empty()) {
      continue;
    }
    const auto& [name, arguments] = *call;
    const auto parsed = nlohmann::json::parse(
        arguments, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (!parsed.is_discarded()) {
      result.calls.emplace_back(/*index=*/-1,
                                std::string(name),
                                parsed.is_object() ? parsed.dump() : "{}");
    }
  }
  return result;
}

StreamingParseResult DeepSeekV3Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  buffer_ += new_text;
  StreamingParseResult result;
  while (!buffer_.empty()) {
    result.normal_text += take_text_before_call(kCallBegin, kCallEnd);
    std::string_view rest(buffer_);
    auto body = take_until(rest, kCallEnd);
    if (!body) {
      break;
    }
    auto call = take_call(*body, tools);
    if (!call) {
      buffer_.erase(/*pos=*/0, buffer_.size() - rest.size());
      continue;
    }
    const auto& [name, arguments] = *call;
    if (!name.empty() && nlohmann::json::accept(arguments)) {
      result.calls.emplace_back(
          current_tool_id_, std::string(name), /*params=*/"");
      result.calls.emplace_back(
          current_tool_id_++, std::nullopt, std::string(arguments));
    }
    buffer_.erase(/*pos=*/0, buffer_.size() - rest.size());
  }
  return result;
}

}  // namespace function_call
}  // namespace xllm

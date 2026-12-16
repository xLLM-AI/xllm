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

#include "glm45_detector.h"

#include <regex>
#include <string_view>
#include <utility>

#include "core/util/utils.h"

namespace xllm {
namespace function_call {

Glm45Detector::Glm45Detector() {
  bot_token_ = "<tool_call>";
  eot_token_ = "</tool_call>";
}

StreamingParseResult Glm45Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  const auto start = text.find(bot_token_);
  std::string normal_text(
      trim_whitespace(std::string_view(text).substr(/*pos=*/0, start)));
  if (start == std::string::npos) {
    return StreamingParseResult(std::move(normal_text));
  }

  try {
    static const std::regex call_pattern(
        /*s=*/R"(<tool_call>[\s\S]*?</tool_call>)");
    static const std::regex detail_pattern(
        /*s=*/R"(<tool_call>([^\n]*)\n([\s\S]*?)</tool_call>)");
    static const std::regex argument_pattern(
        /*s=*/
        R"(<arg_key>([\s\S]*?)</arg_key>\s*<arg_value>([\s\S]*?)</arg_value>)");
    std::vector<ToolCallItem> calls;
    const std::sregex_iterator end;
    for (std::sregex_iterator iter(text.begin(), text.end(), call_pattern);
         iter != end;
         ++iter) {
      const auto match = iter->str();
      std::smatch detail;
      if (std::regex_search(match, detail, detail_pattern)) {
        const auto args = detail[2].str();
        auto arguments = nlohmann::json::object();
        for (std::sregex_iterator arg(
                 args.begin(), args.end(), argument_pattern);
             arg != end;
             ++arg) {
          std::string key(trim_whitespace((*arg)[1].str()));
          std::string value(trim_whitespace((*arg)[2].str()));
          try {
            arguments[key] = nlohmann::json::parse(value);
          } catch (const nlohmann::json::parse_error&) {
            arguments[key] = std::move(value);
          }
        }
        nlohmann::json match_json;
        match_json["name"] = detail[1].str();
        match_json["parameters"] = std::move(arguments);
        auto parsed_calls = parse_base_json(match_json, tools);
        calls.insert(calls.end(),
                     std::make_move_iterator(parsed_calls.begin()),
                     std::make_move_iterator(parsed_calls.end()));
      }
    }

    return StreamingParseResult(std::move(normal_text), std::move(calls));
  } catch (const std::exception& e) {
    LOG(ERROR) << "Error in GLM-4.5 detect_and_parse: " << e.what();
    return StreamingParseResult(text, {});
  }
}

StreamingParseResult Glm45Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  buffer_ += new_text;
  const auto start = buffer_.find(bot_token_);
  if (start == std::string::npos) {
    auto text = util::take_complete_text(buffer_, bot_token_);
    return current_tool_id_ > 0 ? StreamingParseResult()
                                : StreamingParseResult(std::move(text));
  }

  const auto end = buffer_.rfind(eot_token_);
  if (end == std::string::npos || end < start) {
    auto text = buffer_.substr(/*pos=*/0, start);
    buffer_.erase(/*pos=*/0, start);
    return StreamingParseResult(std::move(text));
  }

  const auto consumed = end + eot_token_.size();
  auto result = detect_and_parse(buffer_.substr(/*pos=*/0, consumed), tools);
  buffer_.erase(/*pos=*/0, consumed);
  for (auto& call : result.calls) {
    call.tool_index = current_tool_id_++;
  }
  return result;
}

}  // namespace function_call
}  // namespace xllm

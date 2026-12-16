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

#include "qwen25_detector.h"

#include <absl/strings/match.h>

#include <iterator>
#include <string_view>
#include <utility>

#include "core/util/partial_json_parser.h"

namespace xllm {
namespace function_call {

Qwen25Detector::Qwen25Detector() {
  bot_token_ = "<tool_call>\n";
  eot_token_ = "\n</tool_call>";
}

StreamingParseResult Qwen25Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  const auto start = text.find(bot_token_);
  std::string normal_text(
      trim_whitespace(std::string_view(text).substr(/*pos=*/0, start)));
  std::vector<ToolCallItem> calls;
  for (size_t pos = start; pos != std::string::npos;) {
    const auto begin = pos + bot_token_.size();
    const auto end = text.find(eot_token_, begin);
    if (end == std::string::npos) {
      break;
    }
    pos = text.find(bot_token_, end + eot_token_.size());
    const auto content =
        trim_whitespace(std::string_view(text.data() + begin, end - begin));
    if (!content.empty()) {
      try {
        auto json_obj = nlohmann::json::parse(content);
        auto parsed_calls = parse_base_json(json_obj, tools);

        calls.insert(calls.end(),
                     std::make_move_iterator(parsed_calls.begin()),
                     std::make_move_iterator(parsed_calls.end()));
      } catch (const std::exception& e) {
        LOG(ERROR) << "Failed to parse JSON part: " << content
                   << ", JSON parse error: " << e.what();
      }
    }
  }

  return StreamingParseResult(std::move(normal_text), std::move(calls));
}

StreamingParseResult Qwen25Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  buffer_ += new_text;
  constexpr std::string_view kBareCall = "\n{";
  const auto end_token = std::string_view(eot_token_).substr(/*pos=*/1);
  StreamingParseResult result;
  try {
    while (!buffer_.empty()) {
      const bool subsequent = current_tool_id_ > 0;
      if (!current_tool_name_sent_) {
        result.normal_text += take_text_before_call(
            subsequent ? kBareCall : std::string_view(bot_token_), end_token);
      }
      const bool bare = subsequent && buffer_.starts_with(kBareCall);
      if (!bare && !buffer_.starts_with(bot_token_)) {
        break;
      }
      const auto start = bare ? 1 : bot_token_.size();
      if (start == buffer_.size()) {
        break;
      }
      const auto end = buffer_.find(eot_token_, start);
      if (end != std::string::npos) {
        const auto obj = nlohmann::json::parse(buffer_.begin() + start,
                                               buffer_.begin() + end,
                                               /*cb=*/nullptr,
                                               /*allow_exceptions=*/false);
        buffer_.erase(/*pos=*/0, end + eot_token_.size());
        auto calls = parse_base_json(obj, tools);
        if (current_tool_name_sent_ && !calls.empty()) {
          calls.front().name.reset();
          calls.front().parameters.erase(/*pos=*/0, streamed_bytes_);
        }
        for (auto& call : calls) {
          call.tool_index = current_tool_id_++;
          result.calls.emplace_back(std::move(call));
        }
        arguments_.clear();
        streamed_bytes_ = 0;
        current_tool_name_sent_ = false;
        continue;
      }
      const auto flags =
          current_tool_name_sent_
              ? partial_json::Allow::ALL
              : (partial_json::Allow::ALL & ~partial_json::Allow::STR);
      std::string json_part = buffer_.substr(start);
      auto [obj, end_idx] = partial_json::partial_json_loads(json_part, flags);

      auto name = obj.end();
      if (!current_tool_name_sent_) {
        name = obj.find(/*key=*/"name");
        if (name == obj.end() || !name->is_string()) {
          return result;
        }
        if (tool_names_.empty()) {
          tool_names_ = get_tool_names(tools);
        }
        if (!tool_names_.contains(name->get_ref<const std::string&>())) {
          buffer_.clear();
          return result;
        }
      }
      auto args = obj.find(/*key=*/"arguments");
      const auto params = obj.find(/*key=*/"parameters");
      if (params != obj.end()) {
        if (args != obj.end()) {
          LOG(ERROR) << "Model generated both parameters and arguments";
          return result;
        }
        args = params;
      }

      if (!current_tool_name_sent_) {
        current_tool_name_sent_ = true;
        result.calls.emplace_back(
            current_tool_id_, name->get<std::string>(), /*params=*/"");
        if (args != obj.end()) {
          arguments_ = args->dump();
        }
        return result;
      }
      if (args == obj.end()) {
        return result;
      }

      auto current = args->dump();
      const auto index = current_tool_id_;
      std::string delta;
      json_part.resize(end_idx);
      if (partial_json::is_complete_json(json_part)) {
        if (current.size() > streamed_bytes_) {
          delta = current.substr(streamed_bytes_);
        }
        buffer_.erase(/*pos=*/0, start + end_idx);
        arguments_.clear();
        streamed_bytes_ = 0;
        current_tool_name_sent_ = false;
        ++current_tool_id_;
      } else if (current != arguments_) {
        const auto prefix = absl::FindLongestCommonPrefix(arguments_, current);
        if (prefix.size() > streamed_bytes_) {
          delta = prefix.substr(streamed_bytes_);
          streamed_bytes_ = prefix.size();
        }
        arguments_ = std::move(current);
      }
      if (!delta.empty()) {
        result.calls.emplace_back(index, std::nullopt, std::move(delta));
      }
      break;
    }
  } catch (const std::exception&) {
    return result;
  }
  return result;
}

}  // namespace function_call
}  // namespace xllm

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

#include "function_call/kimik2_detector.h"

#include <re2/re2.h>

#include <string_view>
#include <utility>

#include "core/util/utils.h"

namespace xllm {
namespace function_call {

namespace {
constexpr std::string_view kBegin = "<|tool_call_begin|>";
constexpr std::string_view kEnd = "<|tool_call_end|>";

const re2::RE2 kHeader(
    R"(<\|tool_call_begin\|>\s*([\w.]+):(\d+)\s*<\|tool_call_argument_begin\|>\s*)");
}  // namespace

KimiK2Detector::KimiK2Detector() {
  bot_token_ = "<|tool_calls_section_begin|>";
  eot_token_ = "<|tool_calls_section_end|>";
}

StreamingParseResult KimiK2Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>&) {
  std::string_view rest(text);
  const auto prefix = take_until(rest, bot_token_);
  if (!prefix) {
    return StreamingParseResult(text);
  }
  StreamingParseResult result{std::string(*prefix)};
  std::string_view id;
  int32_t index;
  while (re2::RE2::FindAndConsume(&rest, kHeader, &id, &index)) {
    const auto body = take_until(rest, kEnd);
    if (!body) {
      break;
    }
    const auto args = trim_whitespace(*body);
    if (args.starts_with(/*ch=*/'{') && args.ends_with(/*ch=*/'}')) {
      result.calls.emplace_back(
          index, extract_function_name(id), std::string(args));
    }
  }
  return result;
}

std::string KimiK2Detector::extract_function_name(std::string_view id) {
  constexpr std::string_view prefix = "functions.";
  const auto start = id.find(prefix);
  return start == std::string_view::npos
             ? std::string()
             : std::string(id.substr(start + prefix.size()));
}

StreamingParseResult KimiK2Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>&) {
  buffer_ += new_text;
  StreamingParseResult result;
  while (!buffer_.empty()) {
    if (!current_tool_name_sent_) {
      result.normal_text += take_text_before_call(kBegin, kEnd);
      std::string_view rest(buffer_);
      std::string_view id;
      if (!re2::RE2::FindAndConsume(&rest, kHeader, &id) ||
          !rest.starts_with(/*ch=*/'{')) {
        break;
      }
      result.calls.emplace_back(current_tool_id_,
                                extract_function_name(id),
                                /*params=*/"");
      current_tool_name_sent_ = true;
      buffer_.erase(/*pos=*/0, buffer_.size() - rest.size());
    }
    const auto end = buffer_.find(kEnd);
    const auto size =
        end == std::string::npos
            ? complete_utf8_size(std::string_view(buffer_).substr(
                  /*pos=*/0, util::complete_text_size(buffer_, kEnd)))
            : end;
    if (size) {
      result.calls.emplace_back(
          current_tool_id_, std::nullopt, buffer_.substr(/*pos=*/0, size));
    }
    if (end == std::string::npos) {
      buffer_.erase(/*pos=*/0, size);
      break;
    }
    buffer_.erase(/*pos=*/0, end + kEnd.size());
    ++current_tool_id_;
    current_tool_name_sent_ = false;
  }
  return result;
}

}  // namespace function_call
}  // namespace xllm

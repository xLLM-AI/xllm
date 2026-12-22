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

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "function_call/base_format_detector.h"

namespace xllm {
namespace function_call {

class DeepSeekV32Detector : public BaseFormatDetector {
 public:
  DeepSeekV32Detector();
  DeepSeekV32Detector(const std::string& tool_calls_start_token,
                      const std::string& tool_calls_end_token);

  ~DeepSeekV32Detector() override = default;

  bool has_tool_call(const std::string& text) override;

  StreamingParseResult detect_and_parse(
      const std::string& text,
      const std::vector<JsonTool>& tools) override;

  StreamingParseResult parse_streaming_increment(
      const std::string& new_text,
      const std::vector<JsonTool>& tools) override;

 private:
  class DsmlStream final {
   public:
    bool in_invoke() const { return state_ != State::INVOKE; }
    int32_t completed_calls() const { return index_; }
    std::vector<ToolCallItem> consume(std::string_view& input, bool flush);

   private:
    enum class State : int8_t {
      INVOKE,
      PARAMETER,
      STRING,
      JSON,
      UNTYPED,
      OBJECT
    };
    State state_ = State::INVOKE;
    int32_t index_ = 0;
    bool has_parameters_ = false;
    std::string json_value_;
    std::string pending_delta_;
  };

  DsmlStream stream_;
  std::string invoke_end_token_;
  std::string utf8_buffer_;

  static std::string trim_whitespace(std::string_view str);

  std::pair<std::string, std::string> split_incomplete_utf8(
      const std::string& str) const;

  std::vector<ToolCallItem> parse_json_tool_calls(
      const std::string& text,
      const std::vector<JsonTool>& tools);
};

class DeepSeekV4Detector final : public DeepSeekV32Detector {
 public:
  DeepSeekV4Detector();
};

}  // namespace function_call
}  // namespace xllm

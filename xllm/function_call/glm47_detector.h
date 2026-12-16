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

#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "base_format_detector.h"

namespace xllm {
namespace function_call {

/**
 * Detector for GLM-4.7 and GLM-5 models function call format.
 *
 * Format Structure (compact, no newlines):
 * ```
 * <tool_call>function_name<arg_key>param1</arg_key><arg_value>value1</arg_value><arg_key>param2</arg_key><arg_value>value2</arg_value></tool_call>
 * ```
 *
 * Example:
 * ```
 * <tool_call>get_weather<arg_key>city</arg_key><arg_value>北京</arg_value><arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>
 * ```
 */
class Glm47Detector : public BaseFormatDetector {
 public:
  Glm47Detector();

  virtual ~Glm47Detector() = default;

  StreamingParseResult detect_and_parse(
      const std::string& text,
      const std::vector<JsonTool>& tools) override;

  StreamingParseResult parse_streaming_increment(
      const std::string& new_text,
      const std::vector<JsonTool>& tools) override;

 private:
  // String-based parsing helpers (replaces regex to avoid stack overflow)
  std::vector<std::pair<size_t, size_t>> find_tool_call_ranges(
      const std::string& text) const;

  std::string extract_normal_text(
      const std::string& text,
      const std::vector<std::pair<size_t, size_t>>& ranges) const;

  static std::pair<std::string, std::string_view> parse_tool_call_content(
      std::string_view content);

  static constexpr std::string_view kValueOpen = "<arg_value>";
  static constexpr std::string_view kValueClose = "</arg_value>";
  static std::optional<std::string> next_key(std::string_view& raw);

  size_t cursor_ = 0;
  bool in_value_ = false;
  bool quoted_ = false;

  std::string get_argument_type(const std::string& func_name,
                                const std::string& arg_key,
                                const std::vector<JsonTool>& tools) const;

  nlohmann::json convert_to_number(const std::string& value) const;

  nlohmann::json parse_arguments(std::string_view raw,
                                 const std::string& func_name,
                                 const std::vector<JsonTool>& tools) const;
};

}  // namespace function_call
}  // namespace xllm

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
#include <vector>

#include "base_format_detector.h"

namespace xllm {
namespace function_call {

class Qwen3CoderDetector : public BaseFormatDetector {
 public:
  Qwen3CoderDetector();

  StreamingParseResult detect_and_parse(
      const std::string& text,
      const std::vector<JsonTool>& tools) override;

  StreamingParseResult parse_streaming_increment(
      const std::string& new_text,
      const std::vector<JsonTool>& tools) override;

 private:
  bool json_started_ = false;
  bool is_inside_tool_call_ = false;
  std::string current_func_name_;

  static const nlohmann::ordered_json& get_arguments_config(
      const std::string& func_name,
      const std::vector<JsonTool>& tools);

  static nlohmann::json convert_param_value(
      const std::string& param_value,
      const std::string& param_name,
      const nlohmann::ordered_json& param_config,
      const std::string& func_name);

  static std::optional<std::pair<std::string, std::string>> take_parameter(
      std::string_view& text);
};

}  // namespace function_call
}  // namespace xllm

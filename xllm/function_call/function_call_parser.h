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

#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "function_call/base_format_detector.h"
#include "function_call/tool_call.h"

namespace xllm {
namespace function_call {

bool parses_response_envelope(const std::string& format);

class FunctionCallParser {
 public:
  FunctionCallParser(const std::vector<JsonTool>& tools,
                     const std::string& tool_call_parser);

  ~FunctionCallParser() = default;

  FunctionCallParser(const FunctionCallParser&) = delete;
  FunctionCallParser& operator=(const FunctionCallParser&) = delete;

  bool should_parse(const std::string& text) const;

  std::tuple<std::string, std::vector<ToolCallItem>> parse_non_stream(
      const std::string& full_text);

  StreamingParseResult parse_streaming_increment(const std::string& new_text);

  std::string finish_text() { return detector_->finish_text(); }

  const BaseFormatDetector& detector() const { return *detector_; }

  static std::string get_parser_auto(const std::string& parser,
                                     const std::string& model_type);

 private:
  bool parses_response_envelope_;
  std::unique_ptr<BaseFormatDetector> detector_;
  std::vector<JsonTool> tools_;
};

namespace utils {

std::string generate_tool_call_id();
}  // namespace utils

}  // namespace function_call
}  // namespace xllm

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

#include <string>

#include "base_format_detector.h"

namespace xllm {
namespace function_call {

class DeepSeekV3Detector : public BaseFormatDetector {
 public:
  DeepSeekV3Detector();

  StreamingParseResult detect_and_parse(
      const std::string& text,
      const std::vector<JsonTool>& tools) override;

  StreamingParseResult parse_streaming_increment(
      const std::string& new_text,
      const std::vector<JsonTool>& tools) override;

 private:
  static std::optional<std::pair<std::string_view, std::string_view>> take_call(
      std::string_view& text,
      const std::vector<JsonTool>& tools);
};

}  // namespace function_call
}  // namespace xllm

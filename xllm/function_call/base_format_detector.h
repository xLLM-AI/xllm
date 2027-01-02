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

#include <glog/logging.h>

#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "chat.pb.h"
#include "core/common/types.h"
#include "function_call/tool_call.h"

namespace xllm {
namespace function_call {

class BaseFormatDetector {
 public:
  BaseFormatDetector() = default;
  virtual ~BaseFormatDetector() = default;

  BaseFormatDetector(const BaseFormatDetector&) = delete;
  BaseFormatDetector& operator=(const BaseFormatDetector&) = delete;

  virtual StreamingParseResult detect_and_parse(
      const std::string& text,
      const std::vector<JsonTool>& tools) = 0;

  virtual bool has_tool_call(const std::string& text) {
    return text.find(bot_token_) != std::string::npos;
  }

  virtual StreamingParseResult parse_streaming_increment(
      const std::string& new_text,
      const std::vector<JsonTool>& tools) = 0;

  virtual std::string finish_text();

  ToolCallItem unstreamed_arguments() const;

 protected:
  static std::unordered_set<std::string> get_tool_names(
      const std::vector<JsonTool>& tools);
  static std::vector<ToolCallItem> parse_base_json(
      const nlohmann::json& json_obj,
      const std::vector<JsonTool>& tools);
  static std::optional<std::string_view> take_until(std::string_view& text,
                                                    std::string_view token);
  std::string take_text_before_call(std::string_view begin_token,
                                    std::string_view end_token);
  static size_t complete_utf8_size(std::string_view str);
  static std::string_view trim_whitespace(std::string_view text);

  std::string buffer_;

  int32_t current_tool_id_ = 0;

  bool current_tool_name_sent_ = false;

  std::string bot_token_;
  std::string eot_token_;
  std::string arguments_;
  size_t streamed_bytes_ = 0;
};

}  // namespace function_call
}  // namespace xllm

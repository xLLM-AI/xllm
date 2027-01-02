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

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/message.h"
#include "core/common/prompt_text.h"
#include "core/common/types.h"

namespace xllm {

// Append JSON with the separators, Unicode and float formatting used by
// Python's json.dumps(..., ensure_ascii=False) in native chat templates.
void append_template_json(const nlohmann::ordered_json& value,
                          std::string& out);

inline bool thinking_enabled(const auto& kwargs, bool default_enabled) {
  for (const char* key : {"enable_thinking", "thinking"}) {
    const auto it = kwargs.find(key);
    if (it != kwargs.end()) {
      if (it->is_boolean() && it->template get<bool>()) {
        return true;
      }
      default_enabled = false;
    }
  }
  return default_enabled;
}

enum class ChatTemplateGenerationMode : uint8_t {
  CHAT = 0,
  REASONING = 1,
  UNKNOWN = 2,
};

struct ChatTemplateRenderResult final {
  PromptText prompt;
  ChatTemplateGenerationMode generation_mode =
      ChatTemplateGenerationMode::UNKNOWN;
  // Indices into the original media list if the template reorders images.
  std::vector<size_t> image_order = {};
};

class ChatTemplate {
 public:
  virtual ~ChatTemplate() = default;

  virtual std::optional<std::string> apply(
      const ChatMessages& messages) const = 0;

  virtual std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<xllm::JsonTool>& json_tools,
      const nlohmann::ordered_json& chat_template_kwargs) const = 0;

  virtual std::optional<PromptText> render_prompt(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

  virtual std::optional<ChatTemplateRenderResult> apply_with_generation_mode(
      const ChatMessages& messages,
      const std::vector<xllm::JsonTool>& json_tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

  static ChatTemplateGenerationMode generation_mode_from_prompt(
      std::string_view prompt);
};

}  // namespace xllm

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

#include <string_view>

#include "core/framework/chat_template/chat_template.h"

namespace xllm {

inline constexpr std::string_view kDeepseekImagePlaceholder =
    "<｜deepseek_image｜>";

class DeepseekV4ChatTemplate final : public ChatTemplate {
 public:
  explicit DeepseekV4ChatTemplate(std::string bos_token = {},
                                  bool supports_images = false);

  std::optional<std::string> apply(const ChatMessages& messages) const override;
  std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override;

  std::optional<ChatTemplateRenderResult> apply_with_generation_mode(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override;

 private:
  std::string bos_token_;
  bool supports_images_;
};

}  // namespace xllm

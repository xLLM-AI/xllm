/* Copyright 2026 The xLLM Authors.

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

#include "core/framework/chat_template/deepseek_v4_chat_template.h"

namespace xllm {

inline constexpr std::string_view kDeepseekImagePlaceholder =
    "<｜deepseek_image｜>";

class DeepseekV41ChatTemplate final : public DeepseekV4ChatTemplate {
 public:
  explicit DeepseekV41ChatTemplate(std::string bos_token = {});

 private:
  bool configure_generation(const ChatMessages& messages,
                            const nlohmann::ordered_json& kwargs,
                            RenderOptions& options) const override;
  std::string to_json(const nlohmann::ordered_json& value) const override;
  nlohmann::ordered_json parse_tool_arguments(
      const std::string& text) const override;
  std::optional<nlohmann::ordered_json> tool_schema(
      const JsonFunction& function) const override;
  bool starts_user_turn(const nlohmann::ordered_json& message,
                        int32_t index) const override;
  bool prompts_assistant(std::string_view role,
                         int32_t index,
                         bool last) const override;
  std::optional<MediaContent> project_media(const Message& message,
                                            size_t first_image) const override;
};

}  // namespace xllm

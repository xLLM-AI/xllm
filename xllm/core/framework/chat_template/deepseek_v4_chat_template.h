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

#include "core/framework/chat_template/chat_template.h"

namespace xllm {

class DeepseekV4ChatTemplate : public ChatTemplate {
 public:
  explicit DeepseekV4ChatTemplate(std::string bos_token = {});

  std::optional<std::string> apply(const ChatMessages& messages) const override;
  std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override;

  std::optional<ChatTemplateRenderResult> apply_with_generation_mode(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override;

 protected:
  enum class Version : uint8_t { V4, V41 };
  DeepseekV4ChatTemplate(std::string bos_token, Version version);

  struct MediaContent {
    std::string text;
    std::vector<size_t> image_indices;
  };

 private:
  virtual std::optional<MediaContent> project_media(const Message& message,
                                                    size_t first_image) const;
  std::optional<nlohmann::ordered_json> normalize_messages(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      size_t& prompt_capacity) const;

  std::string bos_token_;
  Version version_;
};

}  // namespace xllm

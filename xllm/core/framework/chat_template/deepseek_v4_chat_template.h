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
  struct PromptFormat {
    std::string_view system;
    std::string_view dsml_prefix;
    std::string_view calls;
    std::string_view text_separator;
  };

  enum class FinalTurn : uint8_t { GENERATE, CLOSE, CONTINUE };

  struct RenderOptions {
    bool thinking;
    bool drop_thinking;
    std::string effort_prompt;
    FinalTurn final_turn = FinalTurn::GENERATE;
  };

  struct MediaContent {
    std::string text;
    std::vector<size_t> image_indices;
  };

  DeepseekV4ChatTemplate(std::string bos_token, PromptFormat format);

 private:
  virtual bool configure_generation(const ChatMessages& messages,
                                    const nlohmann::ordered_json& kwargs,
                                    RenderOptions& options) const;
  virtual std::string to_json(const nlohmann::ordered_json& value) const;
  virtual nlohmann::ordered_json parse_tool_arguments(
      const std::string& text) const;
  virtual std::optional<nlohmann::ordered_json> tool_schema(
      const JsonFunction& function) const;
  virtual bool starts_user_turn(const nlohmann::ordered_json& message,
                                int32_t index) const;
  virtual bool prompts_assistant(std::string_view role,
                                 int32_t index,
                                 bool last) const;
  virtual std::optional<MediaContent> project_media(const Message& message,
                                                    size_t first_image) const;

  nlohmann::ordered_json tool_calls_from_openai_format(
      const Message::ToolCallVec& tool_calls,
      size_t& prompt_capacity) const;
  std::optional<nlohmann::ordered_json> normalize_messages(
      const ChatMessages& messages,
      const std::vector<JsonTool>& tools,
      size_t& prompt_capacity) const;
  int32_t find_last_user_index(const nlohmann::ordered_json& messages) const;
  std::string encode_arguments_to_dsml(
      const nlohmann::ordered_json& arguments) const;
  std::string render_tools(const nlohmann::ordered_json& tools) const;
  std::string render_tool_calls(const nlohmann::ordered_json& tool_calls) const;
  std::string render_message(const nlohmann::ordered_json& messages,
                             int32_t index,
                             int32_t last_user_idx,
                             const RenderOptions& options,
                             std::vector<size_t>& image_order) const;

  std::string bos_token_;
  PromptFormat format_;
};

}  // namespace xllm

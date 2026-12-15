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
#include <minja/chat-template.hpp>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "chat_template/chat_template.h"
#include "common/types.h"
#include "core/framework/chat_template/minijinja_renderer.h"
#include "tokenizer/tokenizer_args.h"

namespace xllm_service {

struct Message {
  struct FunctionCall {
    std::string name;
    std::string arguments;
  };

  struct ToolCall {
    std::string id;
    std::string type;
    FunctionCall function;
  };

  struct MMUrl {
    std::string url;
  };

  struct MMContent {
    MMContent(const std::string& type) : type(type) {}
    MMContent(const std::string& type, const std::string& text)
        : type(type), text(text) {}

    std::string type;

    std::string text;
    std::string thinking;
    std::string signature;
    std::string data;
    std::string id;
    std::string name;
    nlohmann::ordered_json input = nlohmann::ordered_json::object();
    MMUrl image_url;  // image place holder

    MMUrl video_url;  // video place holder
    MMUrl audio_url;  // audio place holder
  };

  using MMContentVec = std::vector<MMContent>;
  using ToolCallVec = std::vector<ToolCall>;
  using Content = std::variant<std::string, MMContentVec>;

  Message() = default;
  Message(const std::string& role, const std::string& content)
      : role(role), content(content) {}

  Message(const std::string& role, const MMContentVec& content)
      : role(role), content(content) {}

  std::string role;
  Content content;
  std::optional<std::string> reasoning_content;
  std::optional<ToolCallVec> tool_calls;
  std::string tool_call_id;
};

// A chat template implementation that uses jinja2 as the template engine.
class JinjaChatTemplate : public ChatTemplate {
 public:
  explicit JinjaChatTemplate(const TokenizerArgs& args,
                             bool use_minijinja = true);

  bool encode_add_special_tokens() const override { return true; }

  std::optional<std::string> apply(const ChatMessages& messages) const;

  std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<xllm_service::JsonTool>& json_tools) const;

  std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<xllm_service::JsonTool>& json_tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override;

  // expose this function for testing
  // apply the template to the values in the json object
  std::optional<std::string> apply(nlohmann::ordered_json& messages) const;

  std::optional<std::string> apply(nlohmann::ordered_json& messages,
                                   const nlohmann::ordered_json& tools) const;

  std::optional<std::string> apply(
      nlohmann::ordered_json& messages,
      const nlohmann::ordered_json& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

 private:
  std::optional<std::string> render_messages(
      const ChatMessages& messages,
      const std::vector<JsonTool>& json_tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

  nlohmann::ordered_json get_mm_content(const Message::MMContentVec& vec) const;

 private:
  std::unique_ptr<xllm::MiniJinjaRenderer> rust_renderer_;
  std::unique_ptr<minja::chat_template> template_;
};

}  // namespace xllm_service

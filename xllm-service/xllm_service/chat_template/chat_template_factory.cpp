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

#include "chat_template/chat_template_factory.h"

#include <utility>
#include <variant>

#include "chat_template/jinja_chat_template.h"
#include "chat_template/mm_content_text.h"
#include "core/common/message.h"
#include "core/common/types.h"
#include "core/framework/chat_template/chat_template_factory.h"
#include "core/framework/chat_template/glm53_chat_template.h"
#include "core/framework/tokenizer/tokenizer_args.h"

namespace xllm_service {
namespace {

xllm::Message to_xllm_message(const Message& msg, bool preserve_parts) {
  xllm::Message out(msg.role, std::string{});
  if (const auto* text = std::get_if<std::string>(&msg.content)) {
    out.content = *text;
  } else {
    const auto& parts = std::get<Message::MMContentVec>(msg.content);
    if (preserve_parts) {
      // GLM consumes the modality tags in their original positions.
      auto& content = out.content.emplace<xllm::MMContentVec>();
      content.reserve(parts.size());
      for (const auto& part : parts) {
        content.emplace_back(part.type, part.text);
      }
    } else {
      out.content = flat_text(parts);
    }
  }
  out.reasoning_content = msg.reasoning_content;
  if (msg.tool_calls.has_value()) {
    xllm::Message::ToolCallVec calls;
    calls.reserve(msg.tool_calls->size());
    for (const auto& call : *msg.tool_calls) {
      xllm::Message::ToolCall out_call;
      out_call.id = call.id;
      out_call.type = call.type;
      out_call.function.name = call.function.name;
      out_call.function.arguments = call.function.arguments;
      calls.emplace_back(std::move(out_call));
    }
    out.tool_calls = std::move(calls);
  }
  if (!msg.tool_call_id.empty()) {
    out.tool_call_id = msg.tool_call_id;
  }
  return out;
}

std::vector<xllm::JsonTool> to_xllm_tools(const std::vector<JsonTool>& tools) {
  std::vector<xllm::JsonTool> out;
  out.reserve(tools.size());
  for (const auto& tool : tools) {
    xllm::JsonTool xllm_tool;
    xllm_tool.type = tool.type;
    xllm_tool.function.name = tool.function.name;
    xllm_tool.function.description = tool.function.description;
    xllm_tool.function.parameters = tool.function.parameters;
    out.emplace_back(std::move(xllm_tool));
  }
  return out;
}

class NativeChatTemplate final : public ChatTemplate {
 public:
  explicit NativeChatTemplate(std::unique_ptr<xllm::ChatTemplate> impl)
      : impl_(std::move(impl)),
        preserve_parts_(dynamic_cast<xllm::Glm53ChatTemplate*>(impl_.get()) !=
                        nullptr) {}

  // Native templates emit their own BOS and role markers.
  bool encode_add_special_tokens() const override { return false; }

  std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<JsonTool>& json_tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override {
    xllm::ChatMessages xllm_messages;
    xllm_messages.reserve(messages.size());
    for (const auto& msg : messages) {
      xllm_messages.emplace_back(to_xllm_message(msg, preserve_parts_));
    }
    return impl_->apply(
        xllm_messages, to_xllm_tools(json_tools), chat_template_kwargs);
  }

 private:
  std::unique_ptr<xllm::ChatTemplate> impl_;
  bool preserve_parts_;
};

}  // namespace

std::unique_ptr<ChatTemplate> create_chat_template(
    const TokenizerArgs& args,
    const std::string& model_type) {
  xllm::TokenizerArgs native_args;
  native_args.chat_template(args.chat_template()).bos_token(args.bos_token());
  if (auto native =
          xllm::ChatTemplateFactory::create_native(native_args, model_type)) {
    return std::make_unique<NativeChatTemplate>(std::move(native));
  }
  return std::make_unique<JinjaChatTemplate>(args);
}

}  // namespace xllm_service

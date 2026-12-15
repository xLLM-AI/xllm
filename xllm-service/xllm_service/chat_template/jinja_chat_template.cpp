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

#include "chat_template/jinja_chat_template.h"

#include <glog/logging.h>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xllm_service {
namespace {

constexpr std::string_view kChatTemplateKwargsPresence =
    "__xllm_chat_template_kwargs_presence";
constexpr std::string_view kChatTemplateKwargsPresenceState =
    "__xllm_chat_template_kwargs_presence_state";

bool has_all_thinking(const std::string& prompt, const ChatMessages& messages) {
  for (const auto& message : messages) {
    const auto* parts = std::get_if<Message::MMContentVec>(&message.content);
    if (!parts) {
      continue;
    }
    for (const auto& part : *parts) {
      if (part.type == "thinking" &&
          prompt.find(part.thinking) == std::string::npos) {
        return false;
      }
    }
  }
  return true;
}

ChatMessages with_thinking_fallback(ChatMessages messages) {
  for (auto& message : messages) {
    const auto* parts = std::get_if<Message::MMContentVec>(&message.content);
    if (!parts || std::ranges::none_of(*parts, [](const auto& part) {
          return part.type == "thinking";
        })) {
      continue;
    }
    std::string text;
    for (const auto& part : *parts) {
      if (part.type == "thinking" && !part.thinking.empty()) {
        text += "<think>" + part.thinking + "</think>\n";
      } else if (part.type == "text" && !part.text.empty()) {
        text += part.text;
        text += '\n';
      }
    }
    if (!text.empty()) {
      text.pop_back();
      message.content = std::move(text);
    }
  }
  return messages;
}

}  // namespace

JinjaChatTemplate::JinjaChatTemplate(const TokenizerArgs& args)
    : renderer_(args.chat_template(),
                args.bos_token(),
                args.eos_token(),
                args.pad_token()) {}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages) const {
  const std::vector<xllm_service::JsonTool> empty_tools;
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages) const {
  // Call the overloaded method with empty tools
  nlohmann::ordered_json empty_tools = nlohmann::json::array();
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm_service::JsonTool>& json_tools) const {
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, json_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm_service::JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  auto prompt = render_messages(messages, json_tools, chat_template_kwargs);
  if (!prompt || has_all_thinking(*prompt, messages)) {
    return prompt;
  }

  // Some templates only render string content. Preserve the thinking blocks
  // they skipped, without flattening messages for templates that support them.
  auto fallback_prompt = render_messages(
      with_thinking_fallback(messages), json_tools, chat_template_kwargs);
  if (fallback_prompt) {
    return fallback_prompt;
  }
  return prompt;
}

std::optional<std::string> JinjaChatTemplate::render_messages(
    const ChatMessages& messages,
    const std::vector<JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  xllm::MiniJinjaInputs inputs;
  inputs.project(messages, json_tools, [&](const Message::MMContent& part) {
    if (part.type == "thinking") {
      inputs.string("type", part.type);
      inputs.string("thinking", part.thinking);
      if (!part.signature.empty()) {
        inputs.string("signature", part.signature);
      }
    } else if (part.type == "redacted_thinking") {
      inputs.string("type", part.type);
      inputs.string("data", part.data);
    } else if (part.type == "tool_use") {
      inputs.string("type", part.type);
      inputs.string("id", part.id);
      inputs.string("name", part.name);
      inputs.json("input", part.input);
    } else {
      inputs.media(part.type);
    }
  });
  return renderer_.render(std::move(inputs), chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools) const {
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(messages, tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  if (!chat_template_kwargs.is_object()) {
    LOG(ERROR) << "chat_template_kwargs must be a JSON object.";
    return std::nullopt;
  }
  if (chat_template_kwargs.contains(kChatTemplateKwargsPresence) ||
      chat_template_kwargs.contains(kChatTemplateKwargsPresenceState)) {
    LOG(ERROR) << "chat_template_kwargs contains reserved key: "
               << (chat_template_kwargs.contains(kChatTemplateKwargsPresence)
                       ? kChatTemplateKwargsPresence
                       : kChatTemplateKwargsPresenceState);
    return std::nullopt;
  }

  if (!messages.is_array()) {
    LOG(ERROR) << "messages must be an array";
    return std::nullopt;
  }
  xllm::MiniJinjaInputs inputs;
  inputs.json_messages(messages);
  inputs.json("tools", tools);
  return renderer_.render(std::move(inputs), chat_template_kwargs);
}

}  // namespace xllm_service

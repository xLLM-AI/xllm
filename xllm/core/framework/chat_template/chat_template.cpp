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

#include "framework/chat_template/chat_template.h"

#include <charconv>
#include <cmath>
#include <utility>

namespace xllm {

void append_template_json(const nlohmann::ordered_json& value,
                          std::string& out) {
  if (value.is_number_float()) {
    // Python switches to scientific notation outside this range and keeps
    // the decimal point for integral floats in fixed notation.
    const double number = value.get<double>();
    const double magnitude = std::abs(number);
    const bool fixed =
        magnitude == 0 || (magnitude >= 1e-4 && magnitude < 1e16);
    char buffer[32];
    const auto result = std::to_chars(
        buffer,
        buffer + sizeof(buffer),
        number,
        fixed ? std::chars_format::fixed : std::chars_format::scientific);
    out.append(buffer, result.ptr);
    if (fixed && std::trunc(number) == number) {
      out += ".0";
    }
    return;
  }
  if (!value.is_structured()) {
    out += value.dump();
    return;
  }
  const bool object = value.is_object();
  out += object ? '{' : '[';
  for (auto it = value.begin(); it != value.end(); ++it) {
    if (it != value.begin()) {
      out += ", ";
    }
    if (object) {
      out += nlohmann::ordered_json(it.key()).dump();
      out += ": ";
    }
    append_template_json(*it, out);
  }
  out += object ? '}' : ']';
}

std::optional<PromptText> ChatTemplate::render_prompt(
    const ChatMessages& messages,
    const std::vector<JsonTool>& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  return std::optional<PromptText>(
      apply(messages, tools, chat_template_kwargs));
}

std::optional<ChatTemplateRenderResult>
ChatTemplate::apply_with_generation_mode(
    const ChatMessages& messages,
    const std::vector<xllm::JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  auto prompt = render_prompt(messages, json_tools, chat_template_kwargs);
  if (!prompt.has_value()) {
    return std::nullopt;
  }
  const ChatTemplateGenerationMode generation_mode =
      generation_mode_from_prompt(prompt->text());
  return ChatTemplateRenderResult{std::move(prompt.value()), generation_mode};
}

ChatTemplateGenerationMode ChatTemplate::generation_mode_from_prompt(
    std::string_view prompt) {
  constexpr std::string_view kJsonWhitespace = " \t\n\r";
  while (!prompt.empty() &&
         kJsonWhitespace.find(prompt.back()) != std::string_view::npos) {
    prompt.remove_suffix(1);
  }
  constexpr std::string_view kThinkingMarker = "<think>";
  constexpr std::string_view kChatMarker = "</think>";
  constexpr std::string_view kKimiThinkingMarker = "<|open|>think<|sep|>";
  constexpr std::string_view kKimiChatMarker = "<|open|>response<|sep|>";
  if (prompt.ends_with(kThinkingMarker) ||
      prompt.ends_with(kKimiThinkingMarker)) {
    return ChatTemplateGenerationMode::REASONING;
  }
  if (prompt.ends_with(kChatMarker) || prompt.ends_with(kKimiChatMarker)) {
    return ChatTemplateGenerationMode::CHAT;
  }
  return ChatTemplateGenerationMode::UNKNOWN;
}

}  // namespace xllm

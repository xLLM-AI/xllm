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

#include "core/framework/chat_template/deepseek_v41_chat_template.h"

#include <absl/strings/str_cat.h>
#include <glog/logging.h>

#include <algorithm>
#include <utility>
#include <variant>

namespace xllm {
namespace {

constexpr std::string_view kTextSeparator = "\n\n";

std::optional<int32_t> reasoning_budget(const nlohmann::ordered_json& kwargs) {
  const auto effort = kwargs.find("reasoning_effort");
  if (effort == kwargs.end() || effort->is_null() || *effort == "high" ||
      *effort == "xhigh" || *effort == "none") {
    return 75;
  }
  if (*effort == "low") {
    return 50;
  }
  if (*effort == "max") {
    return 100;
  }
  if (effort->is_number_integer() && *effort >= 1 && *effort <= 100) {
    return effort->get<int32_t>();
  }
  return std::nullopt;
}

}  // namespace

DeepseekV41ChatTemplate::DeepseekV41ChatTemplate(std::string bos_token)
    : DeepseekV4ChatTemplate(std::move(bos_token),
                             PromptFormat{.system = "<｜System｜>",
                                          .dsml_prefix = "｜DSML｜ ",
                                          .calls = "calls",
                                          .text_separator = kTextSeparator}) {}

bool DeepseekV41ChatTemplate::configure_generation(
    const ChatMessages& messages,
    const nlohmann::ordered_json& kwargs,
    RenderOptions& options) const {
  const auto continuation = kwargs.find("continue_final_message");
  const auto generation = kwargs.find("add_generation_prompt");
  if (continuation != kwargs.end() && *continuation == true) {
    if (messages.empty() || messages.back().role != "assistant") {
      LOG(ERROR) << "continue_final_message requires a final assistant message";
      return false;
    }
    options.final_turn = FinalTurn::CONTINUE;
  } else if (generation != kwargs.end() && *generation == false) {
    options.final_turn = FinalTurn::CLOSE;
  }

  const auto budget = reasoning_budget(kwargs);
  if (!budget) {
    LOG(ERROR) << "Invalid DeepSeek V4.1 reasoning effort";
    return false;
  }
  if (options.thinking) {
    options.effort_prompt =
        absl::StrCat("Reasoning Effort: ",
                     *budget,
                     " (range 1-100, the higher the value, the "
                     "more thorough the reasoning)\n\n");
  }
  return true;
}

std::string DeepseekV41ChatTemplate::to_json(
    const nlohmann::ordered_json& value) const {
  std::string text;
  append_template_json(value, text);
  return text;
}

nlohmann::ordered_json DeepseekV41ChatTemplate::parse_tool_arguments(
    const std::string& text) const {
  // Preserve parameter order when decoding either a JSON object or a
  // JSON-encoded string containing the object.
  auto parsed =
      nlohmann::ordered_json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (parsed.is_string()) {
    parsed = nlohmann::ordered_json::parse(parsed.get_ref<const std::string&>(),
                                           nullptr,
                                           /*allow_exceptions=*/false);
  }
  if (parsed.is_object()) {
    return parsed;
  }
  return {{"arguments", text}};
}

std::optional<nlohmann::ordered_json> DeepseekV41ChatTemplate::tool_schema(
    const JsonFunction& function) const {
  if (function.defer_loading.value_or(false)) {
    return std::nullopt;
  }
  nlohmann::ordered_json schema;
  schema["name"] = function.name;
  schema["description"] = function.description;
  if (!function.parameters.is_null()) {
    schema["parameters"] = function.parameters;
  }
  return schema;
}

bool DeepseekV41ChatTemplate::starts_user_turn(
    const nlohmann::ordered_json& message,
    int32_t index) const {
  const auto& role = message.at("role");
  if (role != "user") {
    return role == "developer" || (role == "system" && index > 0);
  }
  // Tool results stay in the current turn unless a user message was merged
  // into the same block list.
  const auto& blocks = message.at("content_blocks");
  return std::any_of(blocks.begin(), blocks.end(), [](const auto& block) {
    return block.at("type") == "text";
  });
}

bool DeepseekV41ChatTemplate::prompts_assistant(std::string_view role,
                                                int32_t index,
                                                bool last) const {
  return role == "user" || role == "developer" ||
         (role == "system" && index > 0) || (last && role == "assistant");
}

std::optional<DeepseekV41ChatTemplate::MediaContent>
DeepseekV41ChatTemplate::project_media(const Message& message,
                                       size_t first_image) const {
  if (message.role != "user" && message.role != "tool") {
    return std::nullopt;
  }

  const auto& parts = std::get<MMContentVec>(message.content);
  MediaContent content;
  content.image_indices.reserve(parts.size());
  for (size_t i = 0; i < parts.size(); ++i) {
    const auto& part = parts[i];
    if (i != 0) {
      content.text += kTextSeparator;
    }
    if (part.type == "text") {
      content.text += part.text;
    } else if (part.type == "image" || part.type == "image_url") {
      content.text += kDeepseekImagePlaceholder;
      content.image_indices.emplace_back(first_image++);
    } else {
      return std::nullopt;
    }
  }
  return content;
}

}  // namespace xllm

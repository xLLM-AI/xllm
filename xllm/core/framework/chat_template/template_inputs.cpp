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

#include "core/framework/chat_template/template_inputs.h"

#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

namespace xllm {
namespace {

const std::unordered_map<std::string, std::string> kTypeToModality = {
    {"video_url", "video"},
    {"image_url", "image"},
    {"audio_url", "audio"},
    {"image_embedding", "image"},
    {"video_embedding", "video"},
    {"audio_embedding", "audio"}};

nlohmann::ordered_json get_mm_content(const MMContentVec& vec,
                                      bool use_modality_as_content_type) {
  nlohmann::ordered_json content_json = nlohmann::json::array();
  content_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(vec.size());

  for (const auto& item : vec) {
    nlohmann::ordered_json item_json;
    if (item.type == "text") {
      item_json["type"] = item.type;
      item_json["text"] = item.text;
    } else {
      project_media_part(item.type,
                         use_modality_as_content_type,
                         [&](std::string_view key, std::string_view value) {
                           item_json[key] = value;
                         });
    }

    content_json.emplace_back(std::move(item_json));
  }

  return content_json;
}

}  // namespace

std::string_view template_modality(const std::string& type) {
  const auto it = kTypeToModality.find(type);
  return it == kTypeToModality.end() ? std::string_view{}
                                     : std::string_view(it->second);
}

TemplateInputs make_template_inputs(const ChatMessages& messages,
                                    const std::vector<JsonTool>& json_tools,
                                    bool use_modality_as_content_type) {
  // convert the messages to json object
  nlohmann::ordered_json messages_json = nlohmann::json::array();
  messages_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(
      messages.size());
  MessageFeatures features;
  for (const auto& message : messages) {
    nlohmann::ordered_json message_json;
    message_json["role"] = message.role;
    features.has_tool_responses |= message.role == "tool";

    if (std::holds_alternative<std::string>(message.content)) {
      message_json["content"] = std::get<std::string>(message.content);
      features.has_string_content = true;
    } else if (std::holds_alternative<MMContentVec>(message.content)) {
      message_json["content"] =
          get_mm_content(std::get<MMContentVec>(message.content),
                         use_modality_as_content_type);
    }

    if (message.tool_call_id.has_value()) {
      message_json["tool_call_id"] = *message.tool_call_id;
    }

    if (message.reasoning_content.has_value()) {
      message_json["reasoning_content"] = *message.reasoning_content;
    }

    if (message.tool_calls.has_value()) {
      features.has_tool_calls = true;
      nlohmann::ordered_json tool_calls_json = nlohmann::json::array();
      const auto& tool_calls = *message.tool_calls;
      tool_calls_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(
          tool_calls.size());

      for (const auto& tool_call : tool_calls) {
        tool_calls_json.emplace_back(nlohmann::ordered_json{
            {"id", tool_call.id},
            {"type", tool_call.type},
            {"function",
             nlohmann::ordered_json{
                 {"name", tool_call.function.name},
                 {"arguments", tool_call.function.arguments}}}});
      }
      message_json["tool_calls"] = std::move(tool_calls_json);
    }

    messages_json.emplace_back(std::move(message_json));
  }

  nlohmann::ordered_json tools_json = nlohmann::json::array();
  tools_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(
      json_tools.size());

  for (const auto& json_tool : json_tools) {
    tools_json.emplace_back(nlohmann::ordered_json{
        {"type", json_tool.type},
        {"function",
         nlohmann::ordered_json{
             {"name", json_tool.function.name},
             {"description", json_tool.function.description},
             {"parameters", json_tool.function.parameters}}}});
    if (json_tool.function.defer_loading.has_value()) {
      tools_json.back()["function"]["defer_loading"] =
          *json_tool.function.defer_loading;
    }
  }
  return {std::move(messages_json), std::move(tools_json), features};
}

}  // namespace xllm

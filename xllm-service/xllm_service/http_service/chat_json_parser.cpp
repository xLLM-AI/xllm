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

#include "http_service/chat_json_parser.h"

#include <glog/logging.h>

#include <utility>
#include <vector>

namespace xllm_service {
namespace {

constexpr double kDefaultTemperature = 1.0;

ChatJsonResult json_error(const std::string& error) {
  return ChatJsonResult{false, "", error};
}

ChatJsonResult normalized_json_result(nlohmann::json&& json,
                                      std::string&& original,
                                      bool modified) {
  return {
      true, modified ? json.dump() : std::move(original), "", std::move(json)};
}

std::pair<bool, std::string> text_content(const nlohmann::json& content,
                                          std::string* text,
                                          bool* has_image) {
  size_t total_size = 0;
  bool image_in_message = false;
  for (const auto& item : content) {
    if (!item.is_object()) {
      return {false, "Content array item must be an object."};
    }
    const auto type = item.find("type");
    if (type == item.end() || (*type != "text" && *type != "image_url")) {
      return {false, "Content array item type must be 'text' or 'image_url'."};
    }
    if (*type == "image_url") {
      const auto image = item.find("image_url");
      if (image == item.end() || !image->is_object() ||
          !image->contains("url") || !(*image)["url"].is_string() ||
          (*image)["url"] == "") {
        return {false, "Missing or invalid 'image_url.url' in content item."};
      }
      image_in_message = true;
      continue;
    }
    if (!item.contains("text") || !item["text"].is_string()) {
      return {false, "Missing or invalid 'text' field in content item."};
    }
    total_size += item["text"].get_ref<const std::string&>().size();
  }
  if (image_in_message) {
    *has_image = true;
    return {true, ""};
  }

  if (!content.empty()) {
    total_size += content.size() - 1;
  }
  text->clear();
  text->reserve(total_size);

  bool first = true;
  for (const auto& item : content) {
    if (!first) {
      *text += '\n';
    }
    *text += item["text"].get_ref<const std::string&>();
    first = false;
  }
  return {true, ""};
}

}  // namespace

ChatJsonResult normalize_chat_json(std::string json_str) {
  try {
    auto json = nlohmann::json::parse(json_str);
    if (!json.is_object()) {
      return ChatJsonResult{true, std::move(json_str), ""};
    }

    bool modified = false;
    if (!json.contains("temperature") || json["temperature"].is_null()) {
      json["temperature"] = kDefaultTemperature;
      modified = true;
    }

    if (json.contains("reasoning_effort") &&
        json["reasoning_effort"].is_string() &&
        !json["reasoning_effort"].get_ref<const std::string&>().empty()) {
      if (!json.contains("chat_template_kwargs") ||
          json["chat_template_kwargs"].is_null()) {
        json["chat_template_kwargs"] = nlohmann::json::object();
        modified = true;
      }
      if (json["chat_template_kwargs"].is_object() &&
          (!json["chat_template_kwargs"].contains("reasoning_effort") ||
           json["chat_template_kwargs"]["reasoning_effort"] !=
               json["reasoning_effort"])) {
        json["chat_template_kwargs"]["reasoning_effort"] =
            json["reasoning_effort"];
        modified = true;
      }
    }

    if (!json.contains("messages") || !json["messages"].is_array()) {
      return normalized_json_result(
          std::move(json), std::move(json_str), modified);
    }

    bool has_image = false;
    std::vector<std::pair<nlohmann::json*, std::string>> text_messages;
    text_messages.reserve(json["messages"].size());
    for (auto& message : json["messages"]) {
      if (!message.is_object()) {
        return json_error("Message in 'messages' array must be an object.");
      }
      const auto reasoning = message.find("reasoning");
      if (reasoning != message.end() && !reasoning->is_null()) {
        message["reasoning_content"] = std::move(*reasoning);
        message.erase(reasoning);
        modified = true;
      }
      if (!message.contains("content") || !message["content"].is_array()) {
        continue;
      }

      std::string text;
      auto [ok, error] = text_content(message["content"], &text, &has_image);
      if (!ok) {
        return json_error(error);
      }
      text_messages.emplace_back(&message["content"], std::move(text));
    }

    if (has_image) {
      nlohmann::json envelope = nlohmann::json::object();
      for (const char* key :
           {"model", "stream", "stream_options", "streamOptions"}) {
        if (const auto field = json.find(key); field != json.end()) {
          envelope[key] = *field;
        }
      }
      // The gateway also needs the selected tool mode to encode finish_reason.
      if (const auto choice = json.find("tool_choice"); choice != json.end()) {
        envelope["tool_choice"] =
            choice->is_object() ? nlohmann::json(choice->dump()) : *choice;
      }
      return {true, envelope.dump(), "", std::move(json), true};
    }
    for (auto& [content, text] : text_messages) {
      *content = std::move(text);
      modified = true;
    }

    return normalized_json_result(
        std::move(json), std::move(json_str), modified);
  } catch (const nlohmann::json::exception& e) {
    return json_error("Invalid JSON format: " + std::string(e.what()));
  } catch (const std::exception& e) {
    LOG(ERROR) << "Exception during chat JSON normalization: " << e.what();
    return json_error("Internal server error during JSON processing.");
  }
}

}  // namespace xllm_service

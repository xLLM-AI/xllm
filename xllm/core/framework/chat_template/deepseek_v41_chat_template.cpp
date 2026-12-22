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

#include <utility>
#include <variant>

namespace xllm {

DeepseekV41ChatTemplate::DeepseekV41ChatTemplate(std::string bos_token)
    : DeepseekV4ChatTemplate(std::move(bos_token), Version::V41) {}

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
      content.text += "\n\n";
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

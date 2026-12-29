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

#include <string>
#include <utility>

#include "core/common/types.h"

namespace xllm {

// Normalizes chat JSON for the request's protobuf schema.
class ChatJsonParser {
 public:
  virtual ~ChatJsonParser() = default;

  [[nodiscard]] virtual std::pair<Status, std::string> preprocess(
      std::string json_str) const = 0;

  static const ChatJsonParser& anthropic();
};

// Combine text parts into one string and reject non-text parts.
class TextChatJsonParser final : public ChatJsonParser {
 public:
  std::pair<Status, std::string> preprocess(
      std::string json_str) const override;
};

// Preserve multimodal content arrays and wrap plain text as a text part.
class MultimodalChatJsonParser final : public ChatJsonParser {
 public:
  std::pair<Status, std::string> preprocess(
      std::string json_str) const override;
};

// Anthropic Messages API: remaps "content" (string|array) to
// "content_string"/"content_blocks", tool_result fields to protobuf names,
// and "system" (string|array) to "system_string"/"system_blocks" for
// protobuf compatibility.
class AnthropicChatJsonParser final : public ChatJsonParser {
 public:
  std::pair<Status, std::string> preprocess(
      std::string json_str) const override;
};

}  // namespace xllm

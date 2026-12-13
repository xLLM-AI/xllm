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

#pragma once

#include <string>
#include <utility>

namespace xllm {

// Keep the UTF-8 guarantee attached to the exact bytes that were rendered.
// Taking the string for further processing drops that guarantee.
class PromptText final {
 public:
  explicit PromptText(std::string text) : text_(std::move(text)) {}

  const std::string& text() const { return text_; }
  bool has_validated_utf8() const { return validated_utf8_; }
  std::string take_text() && {
    validated_utf8_ = false;
    return std::move(text_);
  }

 private:
  friend class RustChatTemplate;

  std::string text_;
  bool validated_utf8_ = false;
};

}  // namespace xllm

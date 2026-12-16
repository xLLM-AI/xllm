/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "reasoning_detector.h"

#include <string_view>
#include <utility>

#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_replace.h"
#include "core/util/utils.h"

namespace xllm {

ReasoningDetector::ReasoningDetector(const std::string& think_start_token,
                                     const std::string& think_end_token,
                                     bool force_reasoning,
                                     bool stream_reasoning)
    : think_start_token_(think_start_token),
      think_end_token_(think_end_token),
      in_reasoning_(force_reasoning),
      stream_reasoning_(stream_reasoning) {}

ReasoningResult ReasoningDetector::detect_and_parse(
    const std::string& text) const {
  if (!in_reasoning_ && !absl::StrContains(text, think_start_token_)) {
    return {text, std::nullopt};
  }

  const auto stripped = absl::StrReplaceAll(text, {{think_start_token_, ""}});
  const auto content = absl::StripAsciiWhitespace(stripped);
  const auto end = content.find(think_end_token_);
  if (end == std::string_view::npos) {
    return {std::nullopt, std::string(content)};
  }
  return {std::string(absl::StripAsciiWhitespace(
              content.substr(end + think_end_token_.size()))),
          std::string(content.data(), end)};
}

ReasoningResult ReasoningDetector::parse_streaming_increment(
    const std::string& new_text,
    bool finished) {
  buffer_.append(new_text);

  if (!finished && !stripped_think_start_ &&
      buffer_.size() < think_start_token_.size() &&
      think_start_token_.starts_with(buffer_)) {
    return {};
  }

  if (!stripped_think_start_ &&
      absl::StrContains(buffer_, think_start_token_)) {
    absl::StrReplaceAll(
        {{absl::string_view(think_start_token_), absl::string_view()}},
        &buffer_);
    stripped_think_start_ = true;
    in_reasoning_ = true;
  }

  if (!in_reasoning_) {
    return {std::exchange(buffer_, {}), std::nullopt};
  }
  const size_t end = buffer_.find(think_end_token_);
  if (end != std::string::npos) {
    std::string normal(absl::StripAsciiWhitespace(
        std::string_view(buffer_).substr(end + think_end_token_.size())));
    buffer_.resize(end);
    in_reasoning_ = false;
    return {std::move(normal), std::exchange(buffer_, {})};
  }
  if (finished) {
    if (buffer_.empty()) {
      return {};
    }
    return {std::nullopt, std::exchange(buffer_, {})};
  }
  if (!stream_reasoning_) {
    return {};
  }

  auto reasoning = util::take_complete_text(buffer_, think_end_token_);
  if (reasoning.empty()) {
    return {};
  }
  return {std::nullopt, std::move(reasoning)};
}
}  // namespace xllm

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

#include <nlohmann/json.hpp>
#include <string>
namespace xllm {
inline bool thinking_enabled(const nlohmann::json& chat_template_kwargs,
                             const std::string& reasoning_parser_format) {
  // Default to true if reasoning_parser is configured
  // This matches chat template defaults for models like glm47 that enable
  // thinking by default
  bool default_value = !reasoning_parser_format.empty();

  if (chat_template_kwargs.empty()) {
    return default_value;
  }

  // Check for explicit enable_thinking or thinking setting
  // qwen3 and glm45/glm47 use enable_thinking and deepseek-v3 uses thinking
  if (chat_template_kwargs.contains("enable_thinking") ||
      chat_template_kwargs.contains("thinking")) {
    auto get_bool_val = [&](const char* key) {
      auto it = chat_template_kwargs.find(key);
      if (it != chat_template_kwargs.end() && it->is_boolean()) {
        return it->get<bool>();
      }
      return false;
    };
    return get_bool_val("enable_thinking") || get_bool_val("thinking");
  }

  return default_value;
}

}  // namespace xllm

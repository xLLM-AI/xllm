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
inline bool thinking_enabled(const nlohmann::json& kwargs,
                             const std::string& reasoning_parser_format) {
  bool has_flag = false;
  for (const auto* key : {"enable_thinking", "thinking"}) {
    const auto it = kwargs.find(key);
    if (it == kwargs.end()) {
      continue;
    }
    if (it->is_boolean() && it->get<bool>()) {
      return true;
    }
    has_flag = true;
  }
  return !has_flag && !reasoning_parser_format.empty();
}

}  // namespace xllm

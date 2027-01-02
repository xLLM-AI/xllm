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

#include "function_call/base_format_detector.h"

#include <algorithm>
#include <string_view>
#include <utility>

#include "core/util/utils.h"

namespace xllm {
namespace function_call {

std::string_view BaseFormatDetector::trim_whitespace(std::string_view text) {
  constexpr std::string_view whitespace = " \t\n\r\f\v";
  const auto start = text.find_first_not_of(whitespace);
  if (start == std::string_view::npos) {
    return {};
  }
  return text.substr(start, text.find_last_not_of(whitespace) - start + 1);
}

std::unordered_set<std::string> BaseFormatDetector::get_tool_names(
    const std::vector<JsonTool>& tools) {
  std::unordered_set<std::string> names;
  names.reserve(tools.size());
  for (const auto& tool : tools) {
    if (!tool.function.name.empty()) {
      names.insert(tool.function.name);
    }
  }
  return names;
}

std::vector<ToolCallItem> BaseFormatDetector::parse_base_json(
    const nlohmann::json& json_obj,
    const std::vector<JsonTool>& tools) {
  const auto names = get_tool_names(tools);
  std::vector<ToolCallItem> results;

  const auto count = json_obj.is_array() ? json_obj.size() : 1;
  for (size_t i = 0; i < count; ++i) {
    const auto& act = json_obj.is_array() ? json_obj[i] : json_obj;
    if (!act.is_object()) {
      LOG(ERROR) << "Invalid tool call item, expected object, got: "
                 << act.type_name();
      continue;
    }

    const auto name_it = act.find(/*key=*/"name");
    if (name_it == act.end() || !name_it->is_string()) {
      LOG(ERROR) << "Invalid tool call: missing 'name' field or invalid type";
      continue;
    }
    const auto& name = name_it->get_ref<const std::string&>();
    if (!names.contains(name)) {
      LOG(ERROR) << "Model attempted to call undefined function: " << name;
      continue;
    }
    auto args = act.find(/*key=*/"parameters");
    if (args == act.end()) {
      args = act.find(/*key=*/"arguments");
    }
    std::string parameters_str = "{}";
    if (args != act.end() && args->is_object()) {
      parameters_str = args->dump(/*indent=*/-1,
                                  /*indent_char=*/' ',
                                  /*ensure_ascii=*/false,
                                  nlohmann::json::error_handler_t::ignore);
    } else {
      LOG(ERROR) << "Missing or invalid arguments for tool: " << name;
    }
    results.emplace_back(
        /*index=*/-1, name, std::move(parameters_str));
  }

  return results;
}

size_t BaseFormatDetector::complete_utf8_size(std::string_view str) {
  size_t len = str.length();
  size_t start_pos = len;
  for (size_t i = 1; i <= len && i <= 4; ++i) {
    if ((static_cast<unsigned char>(str[len - i]) & 0xC0) != 0x80) {
      start_pos = len - i;
      break;
    }
  }

  if (start_pos == len) {
    return len;
  }

  const unsigned char start_byte = str[start_pos];
  size_t needed = 0;
  if ((start_byte & 0x80) == 0) {
    needed = 1;
  } else if ((start_byte & 0xE0) == 0xC0) {
    needed = 2;
  } else if ((start_byte & 0xF0) == 0xE0) {
    needed = 3;
  } else if ((start_byte & 0xF8) == 0xF0) {
    needed = 4;
  } else {
    return len;
  }

  const size_t available = len - start_pos;
  if (available == needed) {
    return len;
  }

  return start_pos;
}

ToolCallItem BaseFormatDetector::unstreamed_arguments() const {
  if (streamed_bytes_ >= arguments_.size()) {
    return {};
  }
  return {current_tool_id_, std::nullopt, arguments_.substr(streamed_bytes_)};
}

std::optional<std::string_view> BaseFormatDetector::take_until(
    std::string_view& text,
    std::string_view token) {
  const auto end = text.find(token);
  if (end == std::string_view::npos) {
    return std::nullopt;
  }
  const auto prefix = text.substr(/*pos=*/0, end);
  text.remove_prefix(end + token.size());
  return prefix;
}

std::string BaseFormatDetector::finish_text() {
  for (const auto& token :
       {std::string_view(bot_token_), std::string_view(eot_token_)}) {
    if (buffer_.size() < token.size() && token.starts_with(buffer_)) {
      return std::exchange(buffer_, {});
    }
  }
  return {};
}

std::string BaseFormatDetector::take_text_before_call(
    std::string_view begin_token,
    std::string_view end_token) {
  size_t size = std::min(buffer_.find(bot_token_), buffer_.find(begin_token));
  if (size == std::string::npos) {
    size = buffer_.size();
    for (auto token : {std::string_view(bot_token_),
                       begin_token,
                       std::string_view(eot_token_),
                       end_token}) {
      size = std::min(size, util::complete_text_size(buffer_, token));
    }
  }
  std::string text;
  if (size == buffer_.size()) {
    text = std::exchange(buffer_, {});
  } else if (size) {
    text = buffer_.substr(/*pos=*/0, size);
    buffer_.erase(/*pos=*/0, size);
  }
  for (auto token : {std::string_view(eot_token_), end_token}) {
    if (const auto pos = text.find(token); pos != std::string::npos) {
      text.erase(pos, token.size());
    }
  }
  return text;
}

}  // namespace function_call
}  // namespace xllm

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

#include "qwen3_coder_detector.h"

#include <absl/strings/ascii.h>
#include <absl/strings/match.h>

#include <algorithm>
#include <optional>
#include <string_view>
#include <type_traits>
#include <vector>

namespace xllm {
namespace function_call {

namespace {

constexpr std::string_view kFunction = "<function=";
constexpr std::string_view kFunctionEnd = "</function>";
constexpr std::string_view kParameter = "<parameter=";
constexpr std::string_view kParameterEnd = "</parameter>";

template <typename T>
std::optional<T> parse_number(const std::string& text) {
  try {
    size_t end;
    T value;
    if constexpr (std::is_integral_v<T>) {
      value = std::stoll(text, &end);
    } else {
      value = std::stod(text, &end);
    }
    if (end == text.size()) {
      return value;
    }
  } catch (const std::exception&) {
  }
  return std::nullopt;
}

}  // namespace

Qwen3CoderDetector::Qwen3CoderDetector() {
  current_tool_id_ = -1;
  bot_token_ = "<tool_call>";
  eot_token_ = "</tool_call>";
}

const nlohmann::ordered_json& Qwen3CoderDetector::get_arguments_config(
    const std::string& func_name,
    const std::vector<JsonTool>& tools) {
  for (const auto& tool : tools) {
    if (tool.type == "function" && tool.function.name == func_name) {
      const auto& params = tool.function.parameters;
      auto properties = params.find(/*key=*/"properties");
      return properties != params.end() && properties->is_object() ? *properties
                                                                   : params;
    }
  }
  static const auto empty = nlohmann::ordered_json::object();
  return empty;
}

nlohmann::json Qwen3CoderDetector::convert_param_value(
    const std::string& param_value,
    const std::string& param_name,
    const nlohmann::ordered_json& param_config,
    const std::string& func_name) {
  const auto value_text = trim_whitespace(param_value);
  if (absl::EqualsIgnoreCase(value_text, /*piece2=*/"null")) {
    return nullptr;
  }

  const auto param = param_config.find(param_name);
  if (param == param_config.end()) {
    return param_value;
  }
  const auto type = param->find(/*key=*/"type");
  if (type == param->end() || !type->is_string()) {
    return param_value;
  }
  const auto param_type =
      absl::AsciiStrToLower(type->get_ref<const std::string&>());

  if (param_type == "string" || param_type == "str" || param_type == "text" ||
      param_type == "varchar" || param_type == "char" || param_type == "enum") {
    return param_value;
  }

  const std::string trimmed(value_text);
  if (param_type.starts_with(/*prefix=*/"int") ||
      param_type.starts_with(/*prefix=*/"uint") ||
      param_type.starts_with(/*prefix=*/"long") ||
      param_type.starts_with(/*prefix=*/"short") ||
      param_type.starts_with(/*prefix=*/"unsigned")) {
    if (auto value = parse_number<int64_t>(trimmed)) {
      return *value;
    }
    LOG(WARNING) << "Parsed value '" << param_value << "' of parameter '"
                 << param_name << "' is not an integer in tool '" << func_name
                 << "', degrading to string.";
    return param_value;
  }

  if (param_type.starts_with(/*prefix=*/"num") ||
      param_type.starts_with(/*prefix=*/"float")) {
    if (trimmed.find_first_of(/*s=*/".eE") == std::string::npos) {
      if (auto value = parse_number<int64_t>(trimmed)) {
        return *value;
      }
    }
    if (auto value = parse_number<double>(trimmed)) {
      return *value;
    }
    LOG(WARNING) << "Parsed value '" << param_value << "' of parameter '"
                 << param_name << "' is not a float in tool '" << func_name
                 << "', degrading to string.";
    return param_value;
  }

  if (param_type == "boolean" || param_type == "bool" ||
      param_type == "binary") {
    if (absl::EqualsIgnoreCase(trimmed, /*piece2=*/"true")) {
      return true;
    }
    if (!absl::EqualsIgnoreCase(trimmed, /*piece2=*/"false")) {
      LOG(WARNING) << "Parsed value '" << param_value << "' of parameter '"
                   << param_name
                   << "' is not a boolean (`true` or `false`) in tool '"
                   << func_name << "', degrading to false.";
    }
    return false;
  }

  if (param_type == "object" || param_type == "array" || param_type == "arr" ||
      param_type.starts_with(/*prefix=*/"dict") ||
      param_type.starts_with(/*prefix=*/"list")) {
    auto parsed = nlohmann::json::parse(
        param_value, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (!parsed.is_discarded()) {
      return parsed;
    }
    LOG(WARNING) << "Invalid JSON parameter '" << param_name << "' in tool '"
                 << func_name << "', degrading to string.";
    return param_value;
  }

  if (absl::EqualsIgnoreCase(trimmed, /*piece2=*/"true")) {
    return true;
  }
  if (absl::EqualsIgnoreCase(trimmed, /*piece2=*/"false")) {
    return false;
  }

  if (auto value = parse_number<int64_t>(trimmed)) {
    return *value;
  }
  if (auto value = parse_number<double>(trimmed)) {
    return *value;
  }

  auto parsed = nlohmann::json::parse(
      param_value, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (!parsed.is_discarded()) {
    return parsed;
  }

  if (param_value.length() >= 2 && param_value.front() == '\'' &&
      param_value.back() == '\'') {
    return param_value.substr(1, param_value.length() - 2);
  }

  LOG(WARNING) << "Parsed value '" << param_value << "' of parameter '"
               << param_name
               << "' cannot be converted with fallback rules in tool '"
               << func_name << "', degrading to string.";
  return param_value;
}

std::optional<std::pair<std::string, std::string>>
Qwen3CoderDetector::take_parameter(std::string_view& text) {
  auto rest = text;
  if (!take_until(rest, kParameter)) {
    return std::nullopt;
  }
  const auto name = take_until(rest, /*token=*/">");
  if (!name) {
    return std::nullopt;
  }
  const auto end = std::min({rest.find(kParameterEnd),
                             rest.find(kParameter),
                             rest.find(kFunctionEnd)});
  if (end == std::string_view::npos) {
    return std::nullopt;
  }
  auto value = rest.substr(/*pos=*/0, end);
  if (value.starts_with(/*ch=*/'\n')) {
    value.remove_prefix(/*n=*/1);
  }
  if (value.ends_with(/*ch=*/'\n')) {
    value.remove_suffix(/*n=*/1);
  }
  text = rest.substr(end);
  if (text.starts_with(kParameterEnd)) {
    text.remove_prefix(kParameterEnd.size());
  }
  return std::pair{std::string(*name), std::string(value)};
}

StreamingParseResult Qwen3CoderDetector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  StreamingParseResult result;
  auto parse = [&](std::string_view content) {
    while (take_until(content, kFunction)) {
      auto header = take_until(content, /*token=*/">");
      if (!header) {
        return;
      }
      std::string name(*header);
      const auto& config = get_arguments_config(name, tools);
      auto parameters = content;
      if (take_until(content, kFunctionEnd)) {
        parameters.remove_suffix(content.size());
      } else {
        content = {};
      }
      auto args = nlohmann::json::object();
      while (auto field = take_parameter(parameters)) {
        args[field->first] =
            convert_param_value(field->second, field->first, config, name);
      }
      result.calls.emplace_back(
          result.calls.size(), std::move(name), args.dump());
    }
  };
  std::string_view rest(text);
  auto prefix = take_until(rest, bot_token_);
  result.normal_text = prefix ? std::string(*prefix)
                              : text.substr(/*pos=*/0, text.find(kFunction));
  bool wrapped = false;
  while (prefix) {
    auto content = take_until(rest, eot_token_);
    if (!content) {
      break;
    }
    parse(*content);
    wrapped = true;
    prefix = take_until(rest, bot_token_);
  }
  if (!wrapped) {
    parse(text);
  }
  return result;
}

StreamingParseResult Qwen3CoderDetector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  buffer_ += new_text;
  std::vector<ToolCallItem> calls;
  std::string normal_text;
  std::string_view current_slice(buffer_);
  while (!current_slice.empty()) {
    if (current_slice.starts_with(bot_token_)) {
      current_slice.remove_prefix(bot_token_.length());
      is_inside_tool_call_ = true;
      continue;
    }

    if (current_slice.starts_with(kFunction)) {
      size_t end_angle = current_slice.find(/*ch=*/'>');
      if (end_angle == std::string_view::npos) {
        break;
      }

      current_func_name_ = current_slice.substr(kFunction.length(),
                                                end_angle - kFunction.length());
      json_started_ = false;
      calls.emplace_back(++current_tool_id_, current_func_name_, /*params=*/"");
      current_slice.remove_prefix(end_angle + 1);
      continue;
    }

    if (current_slice.starts_with(kParameter)) {
      auto field = take_parameter(current_slice);
      if (!field) {
        break;
      }
      const auto& [param_name, raw_value] = *field;
      const auto converted =
          convert_param_value(raw_value,
                              param_name,
                              get_arguments_config(current_func_name_, tools),
                              current_func_name_);
      calls.emplace_back(current_tool_id_,
                         std::nullopt,
                         (json_started_ ? ", " : "{") +
                             nlohmann::json(param_name).dump() + ": " +
                             converted.dump());
      json_started_ = true;

      continue;
    }

    if (current_slice.starts_with(kFunctionEnd)) {
      calls.emplace_back(
          current_tool_id_, std::nullopt, json_started_ ? "}" : "{}");
      current_slice.remove_prefix(kFunctionEnd.length());
      current_func_name_.clear();
      continue;
    }

    if (current_slice.starts_with(eot_token_)) {
      current_slice.remove_prefix(eot_token_.length());
      is_inside_tool_call_ = false;
      continue;
    }

    if (current_slice.starts_with(/*ch=*/'<')) {
      const std::string_view tags[] = {bot_token_,
                                       eot_token_,
                                       kFunction,
                                       kFunctionEnd,
                                       kParameter,
                                       kParameterEnd};
      if (std::ranges::any_of(tags, [current_slice](auto tag) {
            return tag.starts_with(current_slice);
          })) {
        break;
      }

      if (!is_inside_tool_call_) {
        normal_text.push_back('<');
      }
      current_slice.remove_prefix(/*n=*/1);
      continue;
    }

    const auto size =
        std::min(current_slice.find(/*ch=*/'<'), current_slice.size());
    if (!is_inside_tool_call_) {
      normal_text.append(current_slice.substr(/*pos=*/0, size));
    }
    current_slice.remove_prefix(size);
  }

  buffer_.erase(/*pos=*/0, buffer_.size() - current_slice.size());
  return StreamingParseResult(std::move(normal_text), std::move(calls));
}

}  // namespace function_call
}  // namespace xllm

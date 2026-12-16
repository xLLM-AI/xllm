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

#include "glm47_detector.h"

#include <algorithm>
#include <utility>

#include "core/util/utils.h"

namespace xllm {
namespace function_call {

Glm47Detector::Glm47Detector() {
  bot_token_ = "<tool_call>";
  eot_token_ = "</tool_call>";
}

std::vector<std::pair<size_t, size_t>> Glm47Detector::find_tool_call_ranges(
    const std::string& text) const {
  std::vector<std::pair<size_t, size_t>> ranges;
  // Pre-allocate for typical case: most requests have 1-4 tool calls
  ranges.reserve(4);

  size_t search_pos = 0;
  const size_t bot_len = bot_token_.length();
  const size_t eot_len = eot_token_.length();

  while (search_pos < text.length()) {
    size_t start_pos = text.find(bot_token_, search_pos);
    if (start_pos == std::string::npos) break;

    size_t content_start = start_pos + bot_len;
    size_t end_pos = text.find(eot_token_, content_start);
    if (end_pos == std::string::npos) break;

    ranges.emplace_back(content_start, end_pos);
    search_pos = end_pos + eot_len;
  }
  return ranges;
}

std::string Glm47Detector::extract_normal_text(
    const std::string& text,
    const std::vector<std::pair<size_t, size_t>>& ranges) const {
  std::string normal_text;
  size_t last_end = 0;
  const size_t bot_len = bot_token_.length();
  const size_t eot_len = eot_token_.length();

  for (const auto& range : ranges) {
    size_t block_start = range.first - bot_len;
    if (block_start > last_end) {
      normal_text.append(text, last_end, block_start - last_end);
    }
    last_end = range.second + eot_len;
  }

  const auto trailing = text.find(bot_token_, last_end);
  normal_text.append(text, last_end, trailing - last_end);
  return std::string(trim_whitespace(normal_text));
}

std::pair<std::string, std::string_view> Glm47Detector::parse_tool_call_content(
    std::string_view content) {
  constexpr std::string_view key = "<arg_key>";
  const auto pos = content.find(key);
  return {
      std::string(trim_whitespace(content.substr(/*pos=*/0, pos))),
      pos == std::string_view::npos ? std::string_view{} : content.substr(pos)};
}

std::optional<std::string> Glm47Detector::next_key(std::string_view& raw) {
  constexpr std::string_view key_open = "<arg_key>";
  constexpr std::string_view key_close = "</arg_key>";
  while (!raw.empty()) {
    const auto key = raw.find(key_open);
    if (key == std::string_view::npos) {
      break;
    }
    raw.remove_prefix(key + key_open.size());
    const auto end = raw.find(key_close);
    if (end == std::string_view::npos) {
      break;
    }
    const auto field = trim_whitespace(raw.substr(/*pos=*/0, end));
    raw.remove_prefix(end + key_close.size());
    const auto value = raw.find(kValueOpen);
    if (value == std::string_view::npos) {
      break;
    }
    if (raw.substr(/*pos=*/0, value).find(key_open) == std::string_view::npos) {
      raw.remove_prefix(value + kValueOpen.size());
      return std::string(field);
    }
  }
  return std::nullopt;
}

std::string Glm47Detector::get_argument_type(
    const std::string& func_name,
    const std::string& arg_key,
    const std::vector<JsonTool>& tools) const {
  const auto tool =
      std::find_if(tools.rbegin(), tools.rend(), [&](const auto& t) {
        return t.function.name == func_name;
      });
  if (tool == tools.rend()) {
    return {};
  }
  if (!tool->function.parameters.contains("properties")) {
    return "";
  }

  const auto& properties = tool->function.parameters["properties"];
  if (!properties.contains(arg_key)) {
    return "";
  }

  const auto& prop = properties[arg_key];
  if (prop.contains("type") && prop["type"].is_string()) {
    return prop["type"].get<std::string>();
  }

  return "";
}

nlohmann::json Glm47Detector::convert_to_number(
    const std::string& value) const {
  try {
    std::string trimmed(trim_whitespace(value));
    if (trimmed.find('.') != std::string::npos ||
        trimmed.find('e') != std::string::npos ||
        trimmed.find('E') != std::string::npos) {
      return nlohmann::json(std::stod(trimmed));
    } else {
      return nlohmann::json(std::stoll(trimmed));
    }
  } catch (const std::exception&) {
    return nlohmann::json(value);
  }
}

nlohmann::json Glm47Detector::parse_arguments(
    std::string_view raw,
    const std::string& func_name,
    const std::vector<JsonTool>& tools) const {
  auto arguments = nlohmann::json::object();
  while (auto key = next_key(raw)) {
    const auto end = raw.find(kValueClose);
    if (end == std::string_view::npos) {
      break;
    }
    std::string value(trim_whitespace(raw.substr(/*pos=*/0, end)));
    raw.remove_prefix(end + kValueClose.size());
    const auto type = get_argument_type(func_name, *key, tools);
    auto parsed = nlohmann::json::parse(
        value, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) {
      const auto unescaped = nlohmann::json::parse(
          '"' + value + '"', /*cb=*/nullptr, /*allow_exceptions=*/false);
      if (unescaped.is_string()) {
        parsed = nlohmann::json::parse(unescaped.get_ref<const std::string&>(),
                                       /*cb=*/nullptr,
                                       /*allow_exceptions=*/false);
      }
    }
    if (parsed.is_discarded()) {
      parsed = std::move(value);
    } else if (type == "number" && parsed.is_string()) {
      parsed = convert_to_number(parsed.get_ref<const std::string&>());
    } else if (type == "string" && !parsed.is_string()) {
      parsed = parsed.dump();
    }
    arguments[*key] = std::move(parsed);
  }
  return arguments;
}

StreamingParseResult Glm47Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  std::vector<ToolCallItem> calls;

  try {
    // Use string-based parsing instead of regex to avoid stack overflow
    auto ranges = find_tool_call_ranges(text);

    if (ranges.empty()) {
      return StreamingParseResult(std::string(trim_whitespace(
          std::string_view(text).substr(/*pos=*/0, text.find(bot_token_)))));
    }

    std::string normal_text = extract_normal_text(text, ranges);

    for (const auto& range : ranges) {
      const std::string_view content(text.data() + range.first,
                                     range.second - range.first);
      auto [func_name, args_raw] = parse_tool_call_content(content);
      nlohmann::json match_json;
      match_json["parameters"] = parse_arguments(args_raw, func_name, tools);
      match_json["name"] = std::move(func_name);

      auto parsed_calls = parse_base_json(match_json, tools);
      calls.insert(calls.end(),
                   std::make_move_iterator(parsed_calls.begin()),
                   std::make_move_iterator(parsed_calls.end()));
    }

    return StreamingParseResult(std::move(normal_text), std::move(calls));

  } catch (const std::exception& e) {
    LOG(ERROR) << "Error in GLM-4.7 detect_and_parse: " << e.what();
    return StreamingParseResult(text, {});
  }
}

StreamingParseResult Glm47Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  buffer_ += new_text;
  const auto start = buffer_.find(bot_token_);
  if (start == std::string::npos) {
    size_t pos = 0;
    while ((pos = buffer_.find(eot_token_, pos)) != std::string::npos) {
      buffer_.erase(pos, eot_token_.size());
    }
    return StreamingParseResult(util::take_complete_text(buffer_, bot_token_));
  }

  const auto begin = start + bot_token_.size();
  const auto end = buffer_.find(eot_token_, begin);
  auto [name, raw] = parse_tool_call_content(
      std::string_view(buffer_).substr(begin, end - begin));
  StreamingParseResult result;
  if (!current_tool_name_sent_) {
    if (name.empty() || (raw.empty() && end == std::string::npos)) {
      return {};
    }
    result.normal_text = buffer_.substr(/*pos=*/0, start);
    result.calls.emplace_back(current_tool_id_, name, /*params=*/"");
    current_tool_name_sent_ = true;
    if (end == std::string::npos) {
      return result;
    }
  }

  const auto index = current_tool_id_;
  std::string delta;
  while (cursor_ < raw.size()) {
    if (!in_value_) {
      auto remaining = raw.substr(cursor_);
      const auto field = next_key(remaining);
      if (!field) {
        break;
      }
      const auto type = get_argument_type(name, *field, tools);
      quoted_ = type.empty() || type == "string";
      delta += cursor_ == 0 ? "{" : ", ";
      delta +=
          nlohmann::json(*field).dump(/*indent=*/-1,
                                      /*indent_char=*/' ',
                                      /*ensure_ascii=*/false,
                                      nlohmann::json::error_handler_t::replace);
      delta += quoted_ ? ": \"" : ": ";
      cursor_ = raw.size() - remaining.size();
      in_value_ = true;
    }
    const auto rest = raw.substr(cursor_);
    const auto close = rest.find(kValueClose);
    const auto count = close == std::string_view::npos
                           ? util::complete_text_size(rest, kValueClose)
                           : close;
    auto content = rest.substr(/*pos=*/0, count);
    if (quoted_ && !content.empty()) {
      if (close == std::string_view::npos) {
        content = content.substr(/*pos=*/0, complete_utf8_size(content));
      }
      const auto escaped = nlohmann::json(std::string(content))
                               .dump(
                                   /*indent=*/-1,
                                   /*indent_char=*/' ',
                                   /*ensure_ascii=*/false,
                                   nlohmann::json::error_handler_t::replace);
      delta.append(escaped, /*pos=*/1, escaped.size() - 2);
    } else {
      delta += content;
    }
    cursor_ += content.size();
    if (close == std::string_view::npos) {
      break;
    }
    if (quoted_) {
      delta += '"';
    } else if (close == 0 &&
               raw.substr(/*pos=*/0, cursor_).ends_with(kValueOpen)) {
      delta += "\"\"";
    }
    cursor_ += kValueClose.size();
    in_value_ = false;
  }
  if (end != std::string::npos) {
    delta += cursor_ == 0 ? "{}" : "}";
    buffer_.erase(/*pos=*/0, end + eot_token_.size());
    cursor_ = 0;
    in_value_ = false;
    current_tool_name_sent_ = false;
    ++current_tool_id_;
  }
  if (!delta.empty()) {
    result.calls.emplace_back(index, std::nullopt, std::move(delta));
  }
  return result;
}

}  // namespace function_call
}  // namespace xllm

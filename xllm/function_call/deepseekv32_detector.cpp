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

#include "function_call/deepseekv32_detector.h"

#include <re2/re2.h>

#include <algorithm>
#include <cctype>
#include <iterator>

namespace xllm {
namespace function_call {

DeepSeekV32Detector::DeepSeekV32Detector()
    : DeepSeekV32Detector("<｜DSML｜function_calls>",
                          "</｜DSML｜function_calls>") {}

DeepSeekV32Detector::DeepSeekV32Detector(
    const std::string& tool_calls_start_token,
    const std::string& tool_calls_end_token)
    : BaseFormatDetector() {
  bot_token_ = tool_calls_start_token;
  eot_token_ = tool_calls_end_token;
  invoke_end_token_ = "</｜DSML｜invoke>";
}

DeepSeekV4Detector::DeepSeekV4Detector()
    : DeepSeekV32Detector("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>") {}

std::pair<std::string, std::string> DeepSeekV32Detector::split_incomplete_utf8(
    const std::string& str) const {
  if (str.empty()) {
    return {"", ""};
  }

  size_t len = str.length();
  size_t start_pos = len;
  for (size_t i = 1; i <= len && i <= 4; ++i) {
    if ((static_cast<unsigned char>(str[len - i]) & 0xC0) != 0x80) {
      start_pos = len - i;
      break;
    }
  }

  if (start_pos == len) {
    return {str, ""};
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
    return {str, ""};
  }

  const size_t available = len - start_pos;
  if (available == needed) {
    return {str, ""};
  }

  return {str.substr(0, start_pos), str.substr(start_pos)};
}

namespace {

std::string strip_trailing_markdown_fence(const std::string& text) {
  static const re2::RE2 kTrailingFenceRegex(R"((?:\r?\n)?```[^\n\r`]*\s*$)");
  std::string result = text;
  re2::RE2::Replace(&result, kTrailingFenceRegex, "");
  return result;
}

std::string strip_leading_markdown_fence(const std::string& text) {
  if (text.find("```") == std::string::npos) {
    return text;
  }
  static const re2::RE2 kLeadingFenceRegex(R"(^\s*```[^\n\r`]*\r?\n?)");
  std::string result = text;
  re2::RE2::Replace(&result, kLeadingFenceRegex, "");
  return result;
}

std::string strip_trailing_json_hint(const std::string& text) {
  static const re2::RE2 kTrailingJsonHintRegex(R"((?:\r?\n)\s*(?i:json)\s*$)");
  std::string result = text;
  re2::RE2::Replace(&result, kTrailingJsonHintRegex, "");
  return result;
}

bool is_ascii_whitespace(char ch) {
  return std::isspace(static_cast<unsigned char>(ch)) != 0;
}

bool match_placeholder_token(std::string_view text,
                             size_t pos,
                             size_t end,
                             size_t* token_len) {
  static const std::vector<std::string> kPlaceholderTokens = {
      "、", "，", ",", "。", ".", "·", "…"};

  for (const auto& token : kPlaceholderTokens) {
    if (pos + token.size() <= end && text.substr(pos, token.size()) == token) {
      *token_len = token.size();
      return true;
    }
  }
  return false;
}

bool is_placeholder_only_segment(std::string_view text) {
  size_t start = 0;
  size_t end = text.size();
  while (start < end && is_ascii_whitespace(text[start])) {
    ++start;
  }
  while (end > start && is_ascii_whitespace(text[end - 1])) {
    --end;
  }
  if (start == end) {
    return false;
  }

  size_t pos = start;
  size_t placeholder_count = 0;
  while (pos < end) {
    if (is_ascii_whitespace(text[pos])) {
      ++pos;
      continue;
    }

    size_t token_len = 0;
    if (!match_placeholder_token(text, pos, end, &token_len)) {
      return false;
    }
    pos += token_len;
    ++placeholder_count;
  }
  return placeholder_count >= 2;
}

std::string strip_trailing_placeholder_punctuation(const std::string& text) {
  size_t trimmed_end = text.size();
  while (trimmed_end > 0 && is_ascii_whitespace(text[trimmed_end - 1])) {
    --trimmed_end;
  }
  if (trimmed_end == 0) {
    return "";
  }

  size_t line_start = trimmed_end;
  while (line_start > 0 && text[line_start - 1] != '\n' &&
         text[line_start - 1] != '\r') {
    --line_start;
  }

  if (!is_placeholder_only_segment(std::string_view(text).substr(
          line_start, trimmed_end - line_start))) {
    return text;
  }

  size_t remove_start = line_start;
  if (remove_start > 0 && text[remove_start - 1] == '\n') {
    --remove_start;
    if (remove_start > 0 && text[remove_start - 1] == '\r') {
      --remove_start;
    }
  } else if (remove_start > 0 && text[remove_start - 1] == '\r') {
    --remove_start;
  }

  return text.substr(0, remove_start);
}

std::string strip_leading_placeholder_punctuation(const std::string& text) {
  size_t line_end = 0;
  while (line_end < text.size() && text[line_end] != '\n' &&
         text[line_end] != '\r') {
    ++line_end;
  }

  if (!is_placeholder_only_segment(
          std::string_view(text).substr(0, line_end))) {
    return text;
  }

  size_t remove_end = line_end;
  if (remove_end < text.size() && text[remove_end] == '\r') {
    ++remove_end;
  }
  if (remove_end < text.size() && text[remove_end] == '\n') {
    ++remove_end;
  }
  while (remove_end < text.size() && is_ascii_whitespace(text[remove_end]) &&
         text[remove_end] != '\n' && text[remove_end] != '\r') {
    ++remove_end;
  }

  return text.substr(remove_end);
}

std::string trim_line_trailing_spaces(const std::string& text) {
  static const re2::RE2 kSpacesBeforeNewlineRegex(R"([ \t]+(\r?\n))");
  static const re2::RE2 kSpacesAtEndRegex(R"([ \t]+$)");

  std::string trimmed = text;
  re2::RE2::GlobalReplace(&trimmed, kSpacesBeforeNewlineRegex, R"(\1)");
  re2::RE2::Replace(&trimmed, kSpacesAtEndRegex, "");
  return trimmed;
}

std::string sanitize_text_before_tool_block(const std::string& text) {
  if (text.empty()) {
    return {};
  }
  if (!is_ascii_whitespace(text.back()) &&
      text.find_first_of("\r\n") == std::string::npos &&
      text.find("```") == std::string::npos) {
    return strip_trailing_placeholder_punctuation(text);
  }
  std::string sanitized = text;
  while (true) {
    std::string updated = strip_trailing_markdown_fence(sanitized);
    updated = strip_trailing_json_hint(updated);
    updated = strip_trailing_markdown_fence(updated);
    updated = strip_trailing_placeholder_punctuation(updated);

    if (updated == sanitized) {
      break;
    }
    sanitized = updated;
  }
  return trim_line_trailing_spaces(sanitized);
}

bool ends_with_markdown_fence_prefix(const std::string& text) {
  static const re2::RE2 kTrailingFencePrefixRegex(
      R"((?:\r?\n)?```[^\n\r`]*\s*$)");
  return re2::RE2::PartialMatch(text, kTrailingFencePrefixRegex);
}

bool split_trailing_empty_markdown_fence_block(
    const std::string& text,
    std::string* leading_text,
    std::string* trailing_fence_block) {
  static const re2::RE2 kTrailingEmptyFenceBlockRegex(
      R"(^([\s\S]*?)(```[^\n\r`]*\r?\n(?:\s*\r?\n)*```)[ \t\r\n]*$)");

  return re2::RE2::FullMatch(
      text, kTrailingEmptyFenceBlockRegex, leading_text, trailing_fence_block);
}

size_t find_trailing_whitespace_start(const std::string& text) {
  size_t idx = text.size();
  while (idx > 0 &&
         std::isspace(static_cast<unsigned char>(text[idx - 1])) != 0) {
    --idx;
  }
  return idx;
}

std::string normalize_deferred_whitespace(const std::string& text) {
  if (text.empty()) {
    return text;
  }

  bool has_newline = (text.find('\n') != std::string::npos ||
                      text.find('\r') != std::string::npos);
  if (has_newline) {
    return "\n";
  }

  return " ";
}

}  // namespace

std::string DeepSeekV32Detector::trim_whitespace(std::string_view str) {
  const char* whitespace = " \t\n\r";

  size_t start = str.find_first_not_of(whitespace);
  if (start == std::string_view::npos) {
    return std::string{};
  }

  size_t end = str.find_last_not_of(whitespace);

  return std::string(str.substr(start, end - start + 1));
}

namespace {

constexpr std::string_view kDsmlStart = "<｜DSML｜";
constexpr std::string_view kDsmlEnd = "</｜DSML｜";

std::string_view skip_tag_space(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  return text;
}

size_t find_dsml_tag(std::string_view text,
                     std::string_view marker,
                     std::string_view name) {
  for (size_t pos = text.find(marker); pos != std::string_view::npos;
       pos = text.find(marker, pos + marker.size())) {
    if (skip_tag_space(text.substr(pos + marker.size())).starts_with(name)) {
      return pos;
    }
  }
  return std::string_view::npos;
}

// Retain only a suffix which could still become the closing tag. A failed
// match (e.g. a literal "</" in generated code) belongs to the value.
std::string_view consume_value(std::string_view& input,
                               std::string_view end,
                               bool& complete) {
  size_t pos = find_dsml_tag(input, kDsmlEnd, end);
  complete = pos != std::string_view::npos;
  if (complete) {
    const auto value = input.substr(0, pos);
    input.remove_prefix(input.find('>', pos) + 1);
    return value;
  }

  pos = input.rfind('<');
  if (pos != std::string_view::npos) {
    const auto tail = input.substr(pos);
    if (kDsmlEnd.starts_with(tail) ||
        (tail.starts_with(kDsmlEnd) &&
         end.starts_with(skip_tag_space(tail.substr(kDsmlEnd.size()))))) {
      const auto value = input.substr(0, pos);
      input = tail;
      return value;
    }
  }
  return std::exchange(input, {});
}

std::string json_string(std::string_view text) {
  return nlohmann::json(text).dump(
      -1, ' ', false, nlohmann::json::error_handler_t::ignore);
}

void append_json_string_content(std::string& delta, std::string_view value) {
  // Leave escaping and invalid UTF-8 handling to the JSON serializer.
  if (std::all_of(value.begin(), value.end(), [](unsigned char ch) {
        return ch >= 0x20 && ch < 0x80 && ch != '"' && ch != '\\';
      })) {
    delta.append(value);
    return;
  }
  const std::string quoted = json_string(value);
  delta.append(quoted, 1, quoted.size() - 2);
}

}  // namespace

std::vector<ToolCallItem> DeepSeekV32Detector::DsmlStream::consume(
    std::string_view& input,
    bool flush) {
  static const re2::RE2 kInvoke(
      R"dsml(<｜DSML｜\s*invoke\s+name="([^"]+)"\s*>)dsml");
  static const re2::RE2 kNextTag(
      R"dsml((</｜DSML｜\s*invoke>)|<｜DSML｜\s*parameter\s+name="([^"]+)"(?:\s+string="([^"]*)")?\s*>)dsml");

  std::vector<ToolCallItem> calls;
  std::string delta;
  while (!input.empty()) {
    if (state_ == State::INVOKE) {
      std::string_view name;
      if (input.find('>') == std::string_view::npos ||
          !re2::RE2::FindAndConsume(&input, kInvoke, &name)) {
        break;
      }
      calls.emplace_back(index_, trim_whitespace(name), "");
      has_parameters_ = false;
      state_ = State::PARAMETER;
    }
    if (state_ == State::PARAMETER) {
      input = skip_tag_space(input);
      if (!has_parameters_ && input.starts_with('{')) {
        // The whole invoke body can also be a single JSON object.
        state_ = State::OBJECT;
      } else {
        std::string_view close;
        std::string_view name;
        std::string_view type;
        if (input.find('>') == std::string_view::npos ||
            !re2::RE2::FindAndConsume(&input, kNextTag, &close, &name, &type)) {
          break;
        }
        if (!close.empty()) {
          delta += has_parameters_ ? "}" : "{}";
        } else {
          delta += has_parameters_ ? ',' : '{';
          delta += '"';
          append_json_string_content(delta, trim_whitespace(name));
          delta += "\":";
          has_parameters_ = true;
          if (trim_whitespace(type) == "true") {
            delta += '"';
            state_ = State::STRING;
          } else {
            state_ = type.empty() ? State::UNTYPED : State::JSON;
          }
        }
      }
    }
    if (state_ != State::PARAMETER) {
      bool complete = false;
      const auto value = consume_value(
          input, state_ == State::OBJECT ? "invoke>" : "parameter>", complete);
      if (state_ == State::STRING) {
        append_json_string_content(delta, value);
        if (complete) {
          delta += '"';
        }
      } else {
        // Numbers, nested JSON and the string fallback are ambiguous until
        // the delimiter arrives. Parse once, preserving object key order.
        json_value_ += value;
        if (complete) {
          const auto parsed = nlohmann::ordered_json::parse(
              json_value_, nullptr, /*allow_exceptions=*/false);
          if (state_ == State::OBJECT) {
            delta = parsed.is_object() ? parsed.dump() : "{}";
          } else if (parsed.is_discarded() && state_ == State::UNTYPED) {
            // Without a string attribute the value can be literal text,
            // including significant leading and trailing whitespace.
            delta += json_string(json_value_);
          } else {
            delta += parsed.is_discarded()
                         ? json_string(trim_whitespace(json_value_))
                         : parsed.dump();
          }
          json_value_.clear();
        }
      }
      if (!complete) {
        break;
      }
      if (state_ != State::OBJECT) {
        state_ = State::PARAMETER;
        continue;
      }
    }

    delta.insert(0, pending_delta_);
    calls.emplace_back(index_++, std::nullopt, std::move(delta));
    pending_delta_.clear();
    delta.clear();
    state_ = State::INVOKE;
  }

  // Preserve the existing one-update delay for incomplete argument deltas.
  // Do not retain, re-serialize or diff the already delivered JSON prefix.
  if (!delta.empty()) {
    if (!pending_delta_.empty()) {
      calls.emplace_back(index_, std::nullopt, std::move(pending_delta_));
    }
    pending_delta_ = std::move(delta);
  }
  if (flush && !pending_delta_.empty()) {
    // At a length limit, release known bytes without inventing a closing tag.
    calls.emplace_back(index_, std::nullopt, std::move(pending_delta_));
    pending_delta_.clear();
  }
  return calls;
}

bool DeepSeekV32Detector::has_tool_call(const std::string& text) {
  if (find_dsml_tag(text,
                    kDsmlStart,
                    std::string_view(bot_token_).substr(kDsmlStart.size())) !=
          std::string::npos ||
      find_dsml_tag(text, kDsmlStart, "calls>") != std::string::npos ||
      find_dsml_tag(text, kDsmlStart, "invoke") != std::string::npos) {
    return true;
  }

  // Fallback: Check for JSON format (in case chat_template is not applied)
  // Look for JSON tool_calls pattern: {"tool_calls": [...]} or "tool_calls":
  // [...]
  if (text.find("\"tool_calls\"") != std::string::npos ||
      text.find("'tool_calls'") != std::string::npos ||
      text.find("tool_calls") != std::string::npos) {
    // Additional check: verify it's actually a JSON structure
    size_t tool_calls_pos = text.find("\"tool_calls\"");
    if (tool_calls_pos == std::string::npos) {
      tool_calls_pos = text.find("'tool_calls'");
    }
    if (tool_calls_pos == std::string::npos) {
      tool_calls_pos = text.find("tool_calls");
    }

    if (tool_calls_pos != std::string::npos) {
      // Check if there's a JSON array after "tool_calls"
      size_t array_start = text.find('[', tool_calls_pos);
      if (array_start != std::string::npos) {
        return true;
      }
    }
  }

  return false;
}

// Member function to parse JSON format tool calls
std::vector<ToolCallItem> DeepSeekV32Detector::parse_json_tool_calls(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  std::vector<ToolCallItem> calls;

  try {
    // Try to extract JSON from text
    // Look for {"tool_calls": [...]} pattern
    size_t json_start = text.find('{');
    if (json_start == std::string::npos) {
      return calls;
    }

    // Find the matching closing brace
    int brace_count = 0;
    size_t json_end = json_start;
    bool in_string = false;
    bool escape_next = false;

    for (size_t i = json_start; i < text.length(); ++i) {
      char c = text[i];
      if (escape_next) {
        escape_next = false;
        continue;
      }
      if (c == '\\') {
        escape_next = true;
        continue;
      }
      if (c == '"') {
        in_string = !in_string;
        continue;
      }
      if (in_string) {
        continue;
      }
      if (c == '{') {
        brace_count++;
      } else if (c == '}') {
        brace_count--;
        if (brace_count == 0) {
          json_end = i + 1;
          break;
        }
      }
    }

    if (brace_count != 0) {
      // Incomplete JSON, try to find tool_calls array directly
      size_t tool_calls_pos = text.find("\"tool_calls\"");
      if (tool_calls_pos == std::string::npos) {
        tool_calls_pos = text.find("'tool_calls'");
      }
      if (tool_calls_pos == std::string::npos) {
        tool_calls_pos = text.find("tool_calls");
      }

      if (tool_calls_pos != std::string::npos) {
        size_t array_start = text.find('[', tool_calls_pos);
        if (array_start != std::string::npos) {
          // Try to parse array
          int bracket_count = 0;
          size_t array_end = array_start;
          for (size_t i = array_start; i < text.length(); ++i) {
            char c = text[i];
            if (c == '[') {
              bracket_count++;
            } else if (c == ']') {
              bracket_count--;
              if (bracket_count == 0) {
                array_end = i + 1;
                break;
              }
            }
          }

          if (bracket_count == 0) {
            std::string array_str =
                text.substr(array_start, array_end - array_start);
            try {
              nlohmann::json tool_calls_array =
                  nlohmann::json::parse(array_str);
              if (tool_calls_array.is_array()) {
                for (size_t i = 0; i < tool_calls_array.size(); ++i) {
                  const auto& tool_call = tool_calls_array[i];
                  if (tool_call.contains("name") &&
                      tool_call.contains("arguments")) {
                    std::string func_name =
                        tool_call["name"].get<std::string>();
                    nlohmann::json func_args = nlohmann::json::object();
                    if (tool_call["arguments"].is_string()) {
                      try {
                        func_args = nlohmann::json::parse(
                            tool_call["arguments"].get<std::string>());
                      } catch (const nlohmann::json::parse_error&) {
                        func_args = nlohmann::json::object();
                      }
                    } else {
                      func_args = tool_call["arguments"];
                    }

                    // Use parse_base_json to validate tool name
                    nlohmann::json match_result;
                    match_result["name"] = func_name;
                    match_result["parameters"] = func_args;

                    auto parsed_calls =
                        this->parse_base_json(match_result, tools);
                    calls.insert(calls.end(),
                                 std::make_move_iterator(parsed_calls.begin()),
                                 std::make_move_iterator(parsed_calls.end()));
                  }
                }
              }
            } catch (const nlohmann::json::parse_error&) {
              // Ignore parse errors
            }
          }
        }
      }

      return calls;
    }

    std::string json_str = text.substr(json_start, json_end - json_start);
    nlohmann::json parsed = nlohmann::json::parse(json_str);

    if (parsed.contains("tool_calls") && parsed["tool_calls"].is_array()) {
      const auto& tool_calls_array = parsed["tool_calls"];
      for (size_t i = 0; i < tool_calls_array.size(); ++i) {
        const auto& tool_call = tool_calls_array[i];

        std::string func_name;
        nlohmann::json func_args = nlohmann::json::object();

        if (tool_call.contains("function")) {
          const auto& func = tool_call["function"];
          if (func.contains("name")) {
            func_name = func["name"].get<std::string>();
          }
          if (func.contains("arguments")) {
            if (func["arguments"].is_string()) {
              func_args =
                  nlohmann::json::parse(func["arguments"].get<std::string>());
            } else {
              func_args = func["arguments"];
            }
          }
        } else if (tool_call.contains("name")) {
          func_name = tool_call["name"].get<std::string>();
          if (tool_call.contains("arguments")) {
            if (tool_call["arguments"].is_string()) {
              func_args = nlohmann::json::parse(
                  tool_call["arguments"].get<std::string>());
            } else {
              func_args = tool_call["arguments"];
            }
          }
        }

        if (!func_name.empty()) {
          // Use parse_base_json to validate tool name
          nlohmann::json match_result;
          match_result["name"] = func_name;
          match_result["parameters"] = func_args;

          auto parsed_calls = this->parse_base_json(match_result, tools);
          calls.insert(calls.end(),
                       std::make_move_iterator(parsed_calls.begin()),
                       std::make_move_iterator(parsed_calls.end()));
        }
      }
    }
  } catch (const nlohmann::json::parse_error& e) {
    LOG(ERROR) << "Error parsing JSON tool calls: " << e.what();
  } catch (const std::exception& e) {
    LOG(ERROR) << "Error in parse_json_tool_calls: " << e.what();
  }

  return calls;
}

StreamingParseResult DeepSeekV32Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  // V4 uses tool_calls, while V4.1 also emits a shorter calls wrapper.
  const size_t wrapper = std::min(
      find_dsml_tag(text,
                    kDsmlStart,
                    std::string_view(bot_token_).substr(kDsmlStart.size())),
      find_dsml_tag(text, kDsmlStart, "calls>"));
  const size_t start = wrapper == std::string::npos
                           ? find_dsml_tag(text, kDsmlStart, "invoke")
                           : wrapper;
  std::string normal_text = trim_whitespace(
      start == std::string::npos
          ? text
          : sanitize_text_before_tool_block(text.substr(0, start)));

  // Check for JSON format (fallback)
  bool has_json_format = (text.find("\"tool_calls\"") != std::string::npos ||
                          text.find("'tool_calls'") != std::string::npos ||
                          text.find("tool_calls") != std::string::npos);

  if (start == std::string::npos && !has_json_format) {
    return StreamingParseResult(normal_text, {});
  }

  std::vector<ToolCallItem> calls;

  try {
    if (start != std::string::npos) {
      auto body = std::string_view(text).substr(start);
      if (wrapper != std::string::npos) {
        const size_t end = std::min(
            find_dsml_tag(body,
                          kDsmlEnd,
                          std::string_view(eot_token_).substr(kDsmlEnd.size())),
            find_dsml_tag(body, kDsmlEnd, "calls>"));
        body = body.substr(0, end);
      }
      DsmlStream parser;
      auto events = parser.consume(body, /*flush=*/false);
      const auto indices = get_tool_indices(tools);
      // A single feed yields one name and one complete JSON value per
      // closed invoke. An unfinished final invoke is not a tool call.
      calls.reserve(parser.completed_calls());
      for (int32_t i = 0; i < parser.completed_calls(); ++i) {
        auto& name = events[2 * i].name;
        if (indices.contains(*name)) {
          calls.emplace_back(/*index=*/-1,
                             std::move(name),
                             std::move(events[2 * i + 1].parameters));
        } else {
          LOG(ERROR) << "Model attempted to call undefined function: " << *name;
        }
      }
    }

    // Fallback to JSON format if DSML parsing didn't find anything
    if (calls.empty() && has_json_format) {
      calls = this->parse_json_tool_calls(text, tools);
      // If we found JSON tool calls, remove them from normal_text
      if (!calls.empty()) {
        // Try to remove JSON part from normal_text
        size_t json_start = text.find('{');
        if (json_start != std::string::npos &&
            json_start < normal_text.length()) {
          normal_text =
              sanitize_text_before_tool_block(text.substr(0, json_start));
          normal_text = trim_whitespace(normal_text);
        }
      }
    }

    return StreamingParseResult(std::move(normal_text), std::move(calls));

  } catch (const std::exception& e) {
    LOG(ERROR) << "Error in DeepSeek-V3.2 detect_and_parse: " << e.what();
    return StreamingParseResult(text, {});
  }
}

StreamingParseResult DeepSeekV32Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  if (new_text.empty()) {
    utf8_buffer_.clear();
  } else if (utf8_buffer_.empty() &&
             static_cast<unsigned char>(new_text.back()) < 0x80) {
    buffer_ += new_text;
  } else {
    std::string merged_text = utf8_buffer_ + new_text;
    auto [complete_new_text, incomplete_tail] =
        split_incomplete_utf8(merged_text);
    utf8_buffer_ = incomplete_tail;
    buffer_ += complete_new_text;
  }
  if (stream_.in_invoke() ||
      find_dsml_tag(buffer_, kDsmlStart, "invoke") != std::string::npos) {
    const bool first_invoke =
        stream_.completed_calls() == 0 && !stream_.in_invoke();
    std::string_view input(buffer_);
    auto calls = stream_.consume(input, /*flush=*/new_text.empty());
    std::string prefix;
    if (first_invoke && !calls.empty()) {
      // A speculative step may contain both prose and the first tool name.
      prefix = sanitize_text_before_tool_block(
          buffer_.substr(0, buffer_.find(kDsmlStart)));
    }
    buffer_.erase(0, buffer_.size() - input.size());
    return StreamingParseResult(std::move(prefix), std::move(calls));
  }
  const std::string& current_text = buffer_;

  // Keep split DSML tags until an invoke arrives. Neither prose cleanup nor
  // JSON fallback can consume a buffer containing a DSML marker.
  if (current_text.find("｜DSML｜") != std::string::npos ||
      current_text.find("<｜") != std::string::npos ||
      current_text.find("</｜") != std::string::npos) {
    if (new_text.empty()) {
      buffer_.clear();
    }
    return {};
  }

  const std::string trimmed = trim_whitespace(current_text);
  const bool ends_with_prefix =
      trimmed.ends_with('<') || trimmed.ends_with("</");
  const bool ends_with_open_brace = trimmed.ends_with('{');

  const bool has_fence = current_text.find("```") != std::string::npos;
  std::string text_before_empty_fence_block;
  std::string trailing_empty_fence_block;
  const bool has_trailing_empty_fence_block =
      has_fence &&
      split_trailing_empty_markdown_fence_block(current_text,
                                                &text_before_empty_fence_block,
                                                &trailing_empty_fence_block);

  bool has_json_tool_calls =
      (current_text.find("\"tool_calls\"") != std::string::npos ||
       current_text.find("'tool_calls'") != std::string::npos);

  // Detect incomplete JSON block robustly (handles split key chunks like
  // "tool_ca" + "lls"), so we don't flush partial JSON as normal text.
  bool potentially_json_block = false;
  size_t first_brace = current_text.find('{');
  if (first_brace != std::string::npos) {
    int brace_count = 0;
    bool in_string = false;
    bool escape_next = false;
    for (size_t i = first_brace; i < current_text.length(); ++i) {
      char c = current_text[i];
      if (escape_next) {
        escape_next = false;
        continue;
      }
      if (c == '\\') {
        escape_next = true;
        continue;
      }
      if (c == '"') {
        in_string = !in_string;
        continue;
      }
      if (in_string) {
        continue;
      }
      if (c == '{') {
        brace_count++;
      } else if (c == '}') {
        brace_count--;
      }
    }
    potentially_json_block = (brace_count > 0);
  }

  if (new_text.empty()) {
    if (current_text.empty()) {
      return StreamingParseResult("", {});
    }

    if (has_tool_call(current_text) || has_json_tool_calls ||
        ends_with_prefix || potentially_json_block || ends_with_open_brace) {
      buffer_.clear();
      return StreamingParseResult("", {});
    }

    std::string output_text = has_trailing_empty_fence_block
                                  ? text_before_empty_fence_block
                                  : current_text;
    output_text = sanitize_text_before_tool_block(output_text);
    output_text = strip_leading_markdown_fence(output_text);
    output_text = strip_leading_placeholder_punctuation(output_text);
    buffer_.clear();
    return StreamingParseResult(output_text, {});
  }

  if (!has_tool_call(current_text) && !ends_with_prefix &&
      !has_json_tool_calls && !ends_with_open_brace &&
      !potentially_json_block) {
    if (has_trailing_empty_fence_block) {
      buffer_ = trailing_empty_fence_block;
      std::string leading_text =
          sanitize_text_before_tool_block(text_before_empty_fence_block);
      leading_text = trim_whitespace(leading_text);
      if (!leading_text.empty()) {
        return StreamingParseResult(leading_text, {});
      }
      return StreamingParseResult("", {});
    }

    if (has_fence && ends_with_markdown_fence_prefix(trimmed)) {
      return StreamingParseResult("", {});
    }

    // Remove any stray closing tags
    std::string output_text = current_text;
    size_t pos = 0;
    while ((pos = output_text.find(eot_token_, pos)) != std::string::npos) {
      output_text.erase(pos, eot_token_.length());
    }
    pos = 0;
    while ((pos = output_text.find(invoke_end_token_, pos)) !=
           std::string::npos) {
      output_text.erase(pos, invoke_end_token_.length());
    }

    // Preserve a separator between chunks before sanitizing a potential
    // tool prefix, which otherwise drops a standalone space between words.
    const size_t trailing_ws_start =
        find_trailing_whitespace_start(output_text);
    buffer_ =
        normalize_deferred_whitespace(output_text.substr(trailing_ws_start));
    output_text.resize(trailing_ws_start);
    output_text = sanitize_text_before_tool_block(output_text);
    output_text = strip_leading_markdown_fence(output_text);
    output_text = strip_leading_placeholder_punctuation(output_text);
    return StreamingParseResult(output_text, {});
  }

  try {
    // Handle JSON tool_calls format in streaming mode.
    // Only trigger on quoted key to avoid treating ordinary prose as JSON.
    // If incomplete, keep buffering and wait for more chunks.
    if (has_json_tool_calls) {
      // If the JSON object has started but is not closed yet, do not parse
      // the tool_calls array early. Parsing too early can leak raw JSON into
      // normal_text and then emit a trailing '}' in a later chunk.
      if (potentially_json_block) {
        // Stream out leading prose before the JSON object as soon as possible,
        // then keep only JSON in the buffer to continue incremental parsing.
        size_t json_start = current_text.find('{');
        if (json_start != std::string::npos && json_start > 0) {
          std::string leading_text = sanitize_text_before_tool_block(
              current_text.substr(0, json_start));
          leading_text = trim_whitespace(leading_text);
          buffer_ = current_text.substr(json_start);
          if (!leading_text.empty()) {
            return StreamingParseResult(leading_text, {});
          }
        }
        return StreamingParseResult("", {});
      }

      auto json_calls = this->parse_json_tool_calls(current_text, tools);
      if (!json_calls.empty()) {
        for (size_t i = 0; i < json_calls.size(); ++i) {
          json_calls[i].tool_index = static_cast<int32_t>(i);
        }

        // Remove parsed JSON block from normal text
        std::string normal_text = current_text;
        size_t json_start = current_text.find('{');
        if (json_start != std::string::npos) {
          int brace_count = 0;
          bool in_string = false;
          bool escape_next = false;
          size_t json_end = std::string::npos;

          for (size_t i = json_start; i < current_text.length(); ++i) {
            char c = current_text[i];
            if (escape_next) {
              escape_next = false;
              continue;
            }
            if (c == '\\') {
              escape_next = true;
              continue;
            }
            if (c == '"') {
              in_string = !in_string;
              continue;
            }
            if (in_string) {
              continue;
            }
            if (c == '{') {
              brace_count++;
            } else if (c == '}') {
              brace_count--;
              if (brace_count == 0) {
                json_end = i;
                break;
              }
            }
          }

          if (json_end != std::string::npos) {
            std::string prefix = sanitize_text_before_tool_block(
                current_text.substr(0, json_start));
            std::string suffix =
                strip_leading_markdown_fence(current_text.substr(json_end + 1));
            normal_text = prefix + suffix;
          }
        }

        buffer_.clear();
        return StreamingParseResult(normal_text, json_calls);
      }

      // Incomplete JSON tool_calls block, wait for more chunks.
      return StreamingParseResult("", {});
    }

    return StreamingParseResult();
  } catch (const std::exception& e) {
    LOG(ERROR) << "Error in parse_streaming_increment: " << e.what();
    return StreamingParseResult(current_text, {});
  }
}

}  // namespace function_call
}  // namespace xllm

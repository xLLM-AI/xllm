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

#include "function_call/kimik3_detector.h"

#include <absl/strings/ascii.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "core/util/utils.h"

namespace xllm {
namespace function_call {
namespace {

constexpr std::string_view kSepToken = "<|sep|>";
constexpr std::string_view kResponseStart = "<|open|>response<|sep|>";
constexpr std::string_view kResponseEnd = "<|close|>response<|sep|>";
constexpr std::string_view kMessageEnd = "<|close|>message<|sep|>";

// Only attributes escape entities. A literal closing marker ends even a JSON
// body.
constexpr std::string_view kToolsStart = "<|open|>tools<|sep|>";
constexpr std::string_view kToolsEnd = "<|close|>tools<|sep|>";

struct TagSchema {
  std::string_view start_;
  std::string_view end_;
  std::array<std::string_view, 2> prefixes_;
};

constexpr TagSchema kCall{"<|open|>call",
                          "<|close|>call<|sep|>",
                          {"tool=\"", "index=\""}};
constexpr TagSchema kArgument{"<|open|>argument",
                              "<|close|>argument<|sep|>",
                              {"key=\"", "type=\""}};
constexpr TagSchema kJson{"<|open|>json", "<|close|>json<|sep|>", {"type=\""}};

struct Tag {
  std::array<std::string, 2> attributes_;
  std::string_view body_;
};

std::string decode_attribute(std::string_view value) {
  constexpr std::string_view kQuote = "&quot;";
  constexpr std::string_view kAmp = "&amp;";
  std::string decoded;
  decoded.reserve(value.size());
  while (!value.empty()) {
    const size_t entity = value.find(/*ch=*/'&');
    decoded.append(value.substr(/*pos=*/0, entity));
    if (entity == std::string_view::npos) {
      break;
    }
    value.remove_prefix(entity);
    if (value.starts_with(kQuote)) {
      decoded.push_back(/*ch=*/'"');
      value.remove_prefix(kQuote.size());
    } else if (value.starts_with(kAmp)) {
      decoded.push_back(/*ch=*/'&');
      value.remove_prefix(kAmp.size());
    } else {
      throw std::invalid_argument(
          /*what_arg=*/"Unsupported XTML attribute entity.");
    }
  }
  return decoded;
}

Tag parse_tag(std::string_view& text, const TagSchema& schema) {
  if (!text.starts_with(schema.start_)) {
    throw std::invalid_argument(/*what_arg=*/"Unexpected XTML tag.");
  }
  text.remove_prefix(schema.start_.size());
  const auto separator = text.find(kSepToken);
  if (separator == std::string_view::npos) {
    throw std::invalid_argument(/*what_arg=*/"Unclosed XTML start tag.");
  }

  Tag tag;
  auto attributes =
      absl::StripLeadingAsciiWhitespace(text.substr(/*pos=*/0, separator));
  while (!attributes.empty()) {
    const auto it = std::ranges::find_if(
        schema.prefixes_, [attributes](std::string_view prefix) {
          return !prefix.empty() && attributes.starts_with(prefix);
        });
    if (it == schema.prefixes_.end()) {
      throw std::invalid_argument(/*what_arg=*/"Unexpected XTML attribute.");
    }
    auto& value = tag.attributes_[it - schema.prefixes_.begin()];
    if (!value.empty()) {
      throw std::invalid_argument(/*what_arg=*/"Duplicate XTML attribute.");
    }
    attributes.remove_prefix(it->size());
    const auto quote = attributes.find(/*ch=*/'"');
    if (quote == std::string_view::npos || quote == 0) {
      throw std::invalid_argument(/*what_arg=*/"Invalid XTML attribute value.");
    }
    value = decode_attribute(attributes.substr(/*pos=*/0, quote));
    attributes =
        absl::StripLeadingAsciiWhitespace(attributes.substr(quote + 1));
  }
  if (tag.attributes_[0].empty() ||
      (!schema.prefixes_[1].empty() && tag.attributes_[1].empty())) {
    throw std::invalid_argument(
        /*what_arg=*/"Missing required XTML attribute.");
  }
  text.remove_prefix(separator + kSepToken.size());
  const auto end = text.find(schema.end_);
  if (end == std::string_view::npos) {
    throw std::invalid_argument(/*what_arg=*/"Unclosed XTML tag.");
  }
  tag.body_ = text.substr(/*pos=*/0, end);
  text =
      absl::StripLeadingAsciiWhitespace(text.substr(end + schema.end_.size()));
  return tag;
}

nlohmann::json parse_typed_argument(std::string_view value,
                                    const std::string& type) {
  if (type == "string") {
    return std::string(value);
  }

  std::vector<std::unordered_set<std::string>> object_keys;
  auto reject_duplicate_keys = [&object_keys](
                                   int /*depth*/,
                                   nlohmann::json::parse_event_t event,
                                   nlohmann::json& parsed_value) {
    if (event == nlohmann::json::parse_event_t::object_start) {
      object_keys.emplace_back();
    } else if (event == nlohmann::json::parse_event_t::key) {
      if (!object_keys.back()
               .insert(parsed_value.get_ref<const std::string&>())
               .second) {
        throw std::invalid_argument(
            /*what_arg=*/"Duplicate JSON key in K3 arguments.");
      }
    } else if (event == nlohmann::json::parse_event_t::object_end) {
      object_keys.pop_back();
    }
    return true;
  };
  auto parsed = nlohmann::json::parse(
      value, reject_duplicate_keys, /*allow_exceptions=*/false);
  if (parsed.is_discarded() || type != parsed.type_name()) {
    throw std::invalid_argument(
        /*what_arg=*/"K3 typed argument has an invalid value.");
  }
  return parsed;
}

std::string parse_call_arguments(std::string_view body) {
  body = absl::StripLeadingAsciiWhitespace(body);
  if (body.empty()) {
    return "{}";
  }

  if (body.starts_with(kJson.start_)) {
    const auto [attributes, json] = parse_tag(body, kJson);
    if (attributes[0] != "object") {
      throw std::invalid_argument(
          /*what_arg=*/"K3 json arguments must have object type.");
    }
    if (!body.empty()) {
      throw std::invalid_argument(
          /*what_arg=*/"K3 call mixes argument encodings.");
    }
    return parse_typed_argument(json, attributes[0]).dump();
  }

  nlohmann::ordered_json arguments = nlohmann::ordered_json::object();
  while (!body.empty()) {
    const auto [attributes, value] = parse_tag(body, kArgument);
    const auto& [key, type] = attributes;
    if (arguments.contains(key)) {
      throw std::invalid_argument(
          /*what_arg=*/"Duplicate K3 argument key.");
    }
    arguments[key] = parse_typed_argument(value, type);
  }
  return arguments.dump();
}

std::vector<ToolCallItem> parse_calls(
    std::string_view body,
    const std::unordered_set<std::string>& allowed_tool_names) {
  std::vector<ToolCallItem> calls;
  body = absl::StripLeadingAsciiWhitespace(body);
  while (!body.empty()) {
    auto [attributes, arguments] = parse_tag(body, kCall);
    auto& [name, index_text] = attributes;
    if (index_text != std::to_string(calls.size() + 1)) {
      throw std::invalid_argument(
          /*what_arg=*/"K3 call indices must be sequential and start at one.");
    }
    if (!allowed_tool_names.contains(name)) {
      throw std::invalid_argument(
          /*what_arg=*/"K3 attempted to call an unknown tool.");
    }

    calls.emplace_back(static_cast<int32_t>(calls.size()),
                       std::move(name),
                       parse_call_arguments(arguments));
  }
  return calls;
}

}  // namespace

std::optional<std::vector<ToolCallItem>> KimiK3Detector::parse_response_tail(
    std::string_view text,
    const std::vector<JsonTool>& tools) {
  text = trim_whitespace(text);
  std::optional<std::string_view> body;
  if (text.starts_with(kToolsStart)) {
    text.remove_prefix(kToolsStart.size());
    body = take_until(text, kToolsEnd);
    if (!body) {
      return std::nullopt;
    }
    text = trim_whitespace(text);
  } else if (kToolsStart.starts_with(text)) {
    return std::nullopt;
  }
  if (!text.starts_with(kMessageEnd)) {
    if (kMessageEnd.starts_with(text)) {
      return std::nullopt;
    }
    throw std::invalid_argument(
        /*what_arg=*/"K3 output is missing its message end marker.");
  }
  if (body) {
    if (!tools.empty()) {
      return parse_calls(*body, get_tool_names(tools));
    }
    LOG(WARNING) << "Ignoring Kimi K3 tools block: no tools were declared.";
  }
  return std::vector<ToolCallItem>{};
}

StreamingParseResult KimiK3Detector::detect_and_parse(
    const std::string& text,
    const std::vector<JsonTool>& tools) {
  std::string_view rest = absl::StripLeadingAsciiWhitespace(text);
  if (rest.starts_with(kResponseStart)) {
    rest.remove_prefix(kResponseStart.size());
  } else {
    rest = text;
  }

  const auto end = rest.find(kResponseEnd);
  if (end == std::string_view::npos) {
    return StreamingParseResult(std::string(rest.substr(
        /*pos=*/0, util::complete_text_size(rest, kResponseEnd))));
  }
  StreamingParseResult result(std::string(rest.substr(/*pos=*/0, end)));
  try {
    if (auto calls = parse_response_tail(rest.substr(end + kResponseEnd.size()),
                                         tools)) {
      result.calls = std::move(*calls);
    }
  } catch (const std::exception& error) {
    LOG(ERROR) << "Invalid Kimi K3 XTML output: " << error.what();
  }
  return result;
}

bool KimiK3Detector::has_tool_call(const std::string& text) {
  return text.find(kToolsStart) != std::string::npos;
}

std::string KimiK3Detector::finish_text() {
  if (stream_state_ != StreamState::RESPONSE_START &&
      stream_state_ != StreamState::RESPONSE) {
    return {};
  }
  stream_state_ = StreamState::DONE;
  return detect_and_parse(std::exchange(buffer_, {}), {}).normal_text;
}

StreamingParseResult KimiK3Detector::parse_streaming_increment(
    const std::string& new_text,
    const std::vector<JsonTool>& tools) {
  if (stream_state_ == StreamState::DONE) {
    return {};
  }
  buffer_.append(new_text);
  if (stream_state_ == StreamState::RESPONSE_START) {
    const auto rest = absl::StripLeadingAsciiWhitespace(buffer_);
    if (kResponseStart.starts_with(rest)) {
      return {};
    }
    if (rest.starts_with(kResponseStart)) {
      buffer_.erase(/*pos=*/0,
                    buffer_.size() - rest.size() + kResponseStart.size());
    }
    stream_state_ = StreamState::RESPONSE;
  }

  std::string content_delta;
  if (stream_state_ == StreamState::RESPONSE) {
    const size_t response_end = buffer_.find(kResponseEnd);
    if (response_end == std::string::npos) {
      return StreamingParseResult(
          util::take_complete_text(buffer_, kResponseEnd));
    }
    content_delta = buffer_.substr(/*pos=*/0, response_end);
    buffer_.erase(/*pos=*/0, response_end + kResponseEnd.size());
    stream_state_ = StreamState::TAIL;
  }

  if (buffer_.find(kMessageEnd, tail_search_offset_) == std::string::npos) {
    tail_search_offset_ = buffer_.size() > kMessageEnd.size() - 1
                              ? buffer_.size() - (kMessageEnd.size() - 1)
                              : 0;
    return StreamingParseResult(std::move(content_delta));
  }

  StreamingParseResult result(std::move(content_delta));
  try {
    auto calls = parse_response_tail(buffer_, tools);
    if (!calls) {
      return result;
    }
    result.calls = std::move(*calls);
  } catch (const std::exception& error) {
    LOG(ERROR) << "Invalid streaming Kimi K3 XTML output: " << error.what();
  }
  stream_state_ = StreamState::DONE;
  buffer_.clear();
  return result;
}

}  // namespace function_call
}  // namespace xllm

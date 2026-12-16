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

#include "core/framework/chat_template/glm53_chat_template.h"

#include <charconv>
#include <cmath>
#include <span>
#include <string_view>
#include <unordered_map>
#include <variant>

namespace xllm {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kToolsPrefix =
    "<|system|>\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML "
    "tags:\n"
    "<tools>\n";
constexpr std::string_view kToolsSuffix =
    "</tools>\n\n"
    "For each function call, output the function name and arguments within "
    "the following XML format:\n"
    "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"
    "<arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
    "<arg_value>{arg-value-2}</arg_value>...</tool_call>";

bool option_enabled(const Json& kwargs, const char* name, bool fallback) {
  const auto it = kwargs.find(name);
  if (it == kwargs.end()) {
    return fallback;
  }
  if (it->is_boolean()) {
    return it->get<bool>();
  }
  if (it->is_string()) {
    return !it->get_ref<const std::string&>().empty();
  }
  if (it->is_number()) {
    return *it != 0;
  }
  return !it->empty();
}

// Match the checkpoint's tojson(ensure_ascii=False) separators and key order.
void append_json(const Json& value, std::string& out) {
  if (value.is_number_float()) {
    // Python switches to scientific notation outside this range and keeps
    // the decimal point for integral floats in fixed notation.
    const double number = value.get<double>();
    const double magnitude = std::abs(number);
    const bool fixed =
        magnitude == 0 || (magnitude >= 1e-4 && magnitude < 1e16);
    char buffer[32];
    const auto result = std::to_chars(
        buffer,
        buffer + sizeof(buffer),
        number,
        fixed ? std::chars_format::fixed : std::chars_format::scientific);
    out.append(buffer, result.ptr);
    if (fixed && std::trunc(number) == number) {
      out += ".0";
    }
    return;
  }
  if (!value.is_structured()) {
    out += value.dump();
    return;
  }
  const bool object = value.is_object();
  out += object ? '{' : '[';
  for (auto it = value.begin(); it != value.end(); ++it) {
    if (it != value.begin()) {
      out += ", ";
    }
    if (object) {
      out += Json(it.key()).dump();
      out += ": ";
    }
    append_json(*it, out);
  }
  out += object ? '}' : ']';
}

void append_tools(const std::vector<JsonTool>& tools, std::string& out) {
  out += kToolsPrefix;
  for (const auto& tool : tools) {
    const auto& function = tool.function;
    if (function.defer_loading.value_or(false)) {
      continue;
    }
    out += "{\"name\": ";
    out += Json(function.name).dump();
    out += ", \"description\": ";
    out += Json(function.description).dump();
    out += ", \"parameters\": ";
    append_json(function.parameters, out);
    out += "}\n";
  }
  out += kToolsSuffix;
}

bool append_call(const Message::ToolCall& call, std::string& out) {
  out += "<tool_call>";
  out += call.function.name;
  const auto& raw = call.function.arguments;
  const Json args = raw.empty()
                        ? Json::object()
                        : Json::parse(raw, nullptr, /*allow_exceptions=*/false);
  if (!args.is_object()) {
    return false;
  }
  for (const auto& [key, value] : args.items()) {
    out += "<arg_key>";
    out += key;
    out += "</arg_key><arg_value>";
    if (value.is_string()) {
      out += value.get_ref<const std::string&>();
    } else {
      append_json(value, out);
    }
    out += "</arg_value>";
  }
  out += "</tool_call>";
  return true;
}

void append_content(const Message::Content& content,
                    bool multimodal,
                    std::string& out) {
  if (const auto* text = std::get_if<std::string>(&content)) {
    out += *text;
    return;
  }
  for (const auto& part : std::get<MMContentVec>(content)) {
    std::string_view kind;
    if (part.type == "text") {
      out += part.text;
      continue;
    } else if (part.type == "image" || part.type == "image_url") {
      kind = "image";
    } else if (part.type == "video" || part.type == "video_url") {
      kind = "video";
    } else if (part.type == "audio" || part.type == "audio_url" ||
               part.type == "input_audio") {
      kind = "audio";
    } else {
      continue;
    }
    if (!multimodal) {
      out += "<reminder>You are unable to process this ";
      out += kind;
      out +=
          " because you don't have multi-modal input ability. Try different "
          "methods.</reminder>";
    } else if (kind == "image") {
      out += "<|begin_of_image|><|image|><|end_of_image|>";
    } else if (kind == "video") {
      out += "<|begin_of_video|><|video|><|end_of_video|>";
    } else {
      out += "<|begin_of_audio|><|end_of_audio|>";
    }
  }
}

// GLM has no developer marker. Merge only the initial instruction block,
// leaving later developer turns at their original positions.
size_t append_leading_instructions(std::span<const Message> messages,
                                   bool multimodal,
                                   std::string& out) {
  size_t count = 0;
  bool has_developer = false;
  for (const auto& message : messages) {
    if (message.role == "developer") {
      has_developer = true;
    } else if (message.role != "system") {
      break;
    }
    ++count;
  }
  if (!has_developer) {
    return 0;
  }

  out += "<|system|>";
  bool ends_with_text = false;
  for (const auto& message : messages.first(count)) {
    const auto& content = message.content;
    if (std::visit([](const auto& value) { return value.empty(); }, content)) {
      continue;
    }
    const auto* parts = std::get_if<MMContentVec>(&content);
    if (ends_with_text && (parts == nullptr || parts->front().type == "text")) {
      out += "\n\n";
    }
    append_content(content, multimodal, out);
    ends_with_text = parts == nullptr || parts->back().type == "text";
  }
  return count;
}

// Python str.strip() also recognizes U+001C..U+001F and Unicode whitespace.
std::string_view strip_answer(std::string_view answer) {
  constexpr std::string_view kAscii = " \t\n\r\v\f\x1c\x1d\x1e\x1f";
  constexpr std::string_view kUnicode[] = {"\u0085",
                                           "\u00a0",
                                           "\u1680",
                                           "\u2000",
                                           "\u2001",
                                           "\u2002",
                                           "\u2003",
                                           "\u2004",
                                           "\u2005",
                                           "\u2006",
                                           "\u2007",
                                           "\u2008",
                                           "\u2009",
                                           "\u200a",
                                           "\u2028",
                                           "\u2029",
                                           "\u202f",
                                           "\u205f",
                                           "\u3000"};
  while (!answer.empty()) {
    const size_t first = answer.find_first_not_of(kAscii);
    if (first == std::string_view::npos) {
      return {};
    }
    answer = answer.substr(first, answer.find_last_not_of(kAscii) - first + 1);
    if (static_cast<unsigned char>(answer.front()) < 128 &&
        static_cast<unsigned char>(answer.back()) < 128) {
      break;
    }
    const size_t length = answer.size();
    for (const std::string_view space : kUnicode) {
      if (answer.starts_with(space)) {
        answer.remove_prefix(space.size());
      }
      if (answer.ends_with(space)) {
        answer.remove_suffix(space.size());
      }
    }
    if (answer.size() == length) {
      break;
    }
  }
  return answer;
}

bool append_assistant(const Message& message,
                      bool keep_thinking,
                      bool multimodal,
                      std::string& out) {
  std::string parts;
  std::string_view answer;
  if (const auto* text = std::get_if<std::string>(&message.content)) {
    answer = *text;
  } else {
    append_content(message.content, multimodal, parts);
    answer = parts;
  }
  std::string_view reasoning;
  constexpr std::string_view kOpen = "<think>";
  constexpr std::string_view kClose = "</think>";
  if (message.reasoning_content) {
    reasoning = *message.reasoning_content;
  } else if (const size_t close = answer.find(kClose);
             close != std::string_view::npos) {
    reasoning = answer.substr(0, close);
    const size_t open = reasoning.rfind(kOpen);
    if (open != std::string_view::npos) {
      reasoning.remove_prefix(open + kOpen.size());
    }
    answer.remove_prefix(answer.rfind(kClose) + kClose.size());
  }
  out += "<|assistant|><think>";
  if (keep_thinking) {
    out += reasoning;
  }
  out += "</think>";
  out += strip_answer(answer);
  if (message.tool_calls) {
    for (const auto& call : *message.tool_calls) {
      if (!append_call(call, out)) {
        return false;
      }
    }
  }
  return true;
}

// Only unambiguous IDs allow restoring call order. A partial set of results
// is valid, but a duplicate, missing or unknown ID preserves the whole block.
std::vector<const Message*> order_results(const Message::ToolCallVec& calls,
                                          std::span<const Message> results) {
  std::unordered_map<std::string_view, size_t> positions;
  positions.reserve(calls.size());
  for (size_t i = 0; i < calls.size(); ++i) {
    if (calls[i].id.empty() || !positions.emplace(calls[i].id, i).second) {
      return {};
    }
  }
  std::vector<const Message*> ordered(calls.size(), nullptr);
  for (const auto& result : results) {
    if (!result.tool_call_id) {
      return {};
    }
    const auto it = positions.find(*result.tool_call_id);
    if (it == positions.end() || ordered[it->second] != nullptr) {
      return {};
    }
    ordered[it->second] = &result;
  }
  return ordered;
}

void append_results(const Message* previous,
                    std::span<const Message> results,
                    bool multimodal,
                    std::string& out) {
  out += "<|observation|>";
  const auto append_response = [&](const Message& message) {
    out += "<tool_response>";
    append_content(message.content, multimodal, out);
    out += "</tool_response>";
  };
  if (results.size() > 1 && previous != nullptr &&
      previous->role == "assistant" && previous->tool_calls) {
    const auto ordered = order_results(*previous->tool_calls, results);
    if (!ordered.empty()) {
      for (const Message* result : ordered) {
        if (result != nullptr) {
          append_response(*result);
        }
      }
      return;
    }
  }
  for (const auto& result : results) {
    append_response(result);
  }
}

}  // namespace

std::optional<std::string> Glm53ChatTemplate::apply(
    const ChatMessages& messages) const {
  return apply(messages, {}, {});
}

std::optional<std::string> Glm53ChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<JsonTool>& tools,
    const Json& chat_template_kwargs) const {
  if (!chat_template_kwargs.is_null() && !chat_template_kwargs.is_object()) {
    return std::nullopt;
  }
  // Reserve the payload and role markers up front so appending the generation
  // prompt never forces another copy of a long text-only conversation.
  size_t capacity = 128 + 48 * messages.size();
  size_t last_user = 0;
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& message = messages[i];
    if (message.role == "user") {
      last_user = i;
    }
    if (const auto* text = std::get_if<std::string>(&message.content)) {
      capacity += text->size();
    } else {
      for (const auto& part : std::get<MMContentVec>(message.content)) {
        capacity += part.text.size();
      }
    }
    if (message.reasoning_content) {
      capacity += message.reasoning_content->size();
    }
  }
  std::string out;
  out.reserve(capacity);
  out += "[gMASK]<sop><|system|>Reasoning Effort: ";
  const auto effort = chat_template_kwargs.find("reasoning_effort");
  if (effort != chat_template_kwargs.end() && *effort == "low") {
    out += "Low";
  } else if (effort != chat_template_kwargs.end() && *effort == "high") {
    out += "High";
  } else {
    out += "Max";
  }
  if (!tools.empty()) {
    append_tools(tools, out);
  }
  const bool clear = option_enabled(
      chat_template_kwargs, "clear_thinking", /*fallback=*/false);
  const size_t start = append_leading_instructions(messages, multimodal_, out);
  for (size_t i = start; i < messages.size(); ++i) {
    const auto& message = messages[i];
    if (message.role == "user" || message.role == "system" ||
        message.role == "developer") {
      out += message.role == "user" ? "<|user|>" : "<|system|>";
      append_content(message.content, multimodal_, out);
    } else if (message.role == "assistant") {
      if (!append_assistant(
              message, !clear || i >= last_user, multimodal_, out)) {
        return std::nullopt;
      }
    } else if (message.role == "tool") {
      const size_t start = i;
      while (i + 1 < messages.size() && messages[i + 1].role == "tool") {
        ++i;
      }
      append_results(start == 0 ? nullptr : &messages[start - 1],
                     std::span(messages).subspan(start, i + 1 - start),
                     multimodal_,
                     out);
    }
  }
  if (option_enabled(
          chat_template_kwargs, "add_generation_prompt", /*fallback=*/true)) {
    out += "<|assistant|><think>";
  }
  return out;
}

}  // namespace xllm

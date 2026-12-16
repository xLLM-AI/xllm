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

#include "core/framework/chat_template/deepseek_v32_chat_template.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <absl/strings/str_replace.h>
#include <glog/logging.h>

#include <cstdint>
#include <exception>
#include <sstream>
#include <utility>
#include <variant>

namespace xllm {
namespace {

constexpr const char* kBosToken = "<｜begin▁of▁sentence｜>";
constexpr const char* kThinkingStartToken = "<think>";
constexpr const char* kThinkingEndToken = "</think>";
constexpr const char* kDsmlToken = "｜DSML｜";
constexpr const char* kToolsSystemTemplate =
    "## Tools\n"
    "You have access to a set of tools you can "
    "use to answer the user's question.\n"
    "You can invoke functions by writing a "
    "\"<{dsml_token}function_calls>\" block like "
    "the following as part of your reply to the "
    "user:\n"
    "<{dsml_token}function_calls>\n"
    "<{dsml_token}invoke name=\"$FUNCTION_NAME\">\n"
    "<{dsml_token}parameter "
    "name=\"$PARAMETER_NAME\" "
    "string=\"true|false\">"
    "$PARAMETER_VALUE"
    "</{dsml_token}parameter>\n"
    "...\n"
    "</{dsml_token}invoke>\n"
    "<{dsml_token}invoke "
    "name=\"$FUNCTION_NAME2\">\n"
    "...\n"
    "</{dsml_token}invoke>\n"
    "</{dsml_token}function_calls>\n"
    "String and scalar parameters should be "
    "specified as is without any escaping or "
    "quotes, while lists and objects should use "
    "JSON format. The \"string\" attribute should "
    "be set to \"true\" for string type parameters "
    "and \"false\" for other types (numbers, "
    "booleans, arrays, objects).\n"
    "If the thinking_mode is enabled, then after "
    "function results you should strongly consider "
    "outputting a thinking block. "
    "Here is an example:\n"
    "<{dsml_token}function_calls>\n"
    "...\n"
    "</{dsml_token}function_calls>\n"
    "<function_results>\n"
    "...\n"
    "</function_results>\n"
    "{thinking_start_token}...thinking about "
    "results{thinking_end_token}\n"
    "Here are the functions available in "
    "JSONSchema format:\n"
    "<functions>\n"
    "{tool_schemas}\n"
    "</functions>\n";

constexpr const char* kAssistantMessageTemplate =
    "{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>";
constexpr const char* kResponseFormatTemplate =
    "## Response Format:\n\n"
    "You MUST strictly adhere to the following schema to reply:\n"
    "{schema}";
constexpr const char* kToolCallTemplate =
    "<{dsml_token}invoke name=\"{name}\">\n{arguments}\n</{dsml_token}invoke>";
constexpr const char* kToolCallsTemplate =
    "<{dsml_token}function_calls>\n{tool_calls}\n</{dsml_token}function_calls>";

constexpr const char* kRoleSystem = "system";
constexpr const char* kRoleDeveloper = "developer";
constexpr const char* kRoleUser = "user";
constexpr const char* kRoleTool = "tool";
constexpr const char* kRoleAssistant = "assistant";

constexpr const char* kThinkingModeThinking = "thinking";
constexpr const char* kThinkingModeChat = "chat";

std::string to_json(const nlohmann::ordered_json& value) {
  try {
    return value.dump(/*indent=*/-1,
                      /*indent_char=*/' ',
                      /*ensure_ascii=*/false,
                      nlohmann::json::error_handler_t::replace);
  } catch (const std::exception&) {
    return value.dump(/*indent=*/-1,
                      /*indent_char=*/' ',
                      /*ensure_ascii=*/true,
                      nlohmann::json::error_handler_t::replace);
  }
}

bool get_thinking_enabled(const nlohmann::ordered_json& kwargs) {
  if (kwargs.contains("thinking") && kwargs["thinking"].is_boolean()) {
    return kwargs["thinking"].get<bool>();
  }
  if (kwargs.contains("enable_thinking") &&
      kwargs["enable_thinking"].is_boolean()) {
    return kwargs["enable_thinking"].get<bool>();
  }
  return false;
}

std::string get_thinking_mode(const nlohmann::ordered_json& kwargs) {
  if (kwargs.contains("thinking_mode") && kwargs["thinking_mode"].is_string()) {
    return kwargs["thinking_mode"].get<std::string>();
  }
  return get_thinking_enabled(kwargs) ? kThinkingModeThinking
                                      : kThinkingModeChat;
}

nlohmann::ordered_json tool_calls_from_openai_format(
    const Message::ToolCallVec& tool_calls,
    size_t& prompt_capacity) {
  nlohmann::ordered_json out = nlohmann::ordered_json::array();
  out.get_ref<nlohmann::ordered_json::array_t&>().reserve(tool_calls.size());
  for (const Message::ToolCall& tool_call : tool_calls) {
    prompt_capacity += tool_call.function.name.size() +
                       tool_call.function.arguments.size() + 128;
    nlohmann::ordered_json args_json = nlohmann::json::object();
    if (!tool_call.function.arguments.empty()) {
      try {
        args_json = nlohmann::json::parse(tool_call.function.arguments);
      } catch (const std::exception&) {
        args_json = nlohmann::json::object();
      }
    }
    nlohmann::ordered_json item;
    item["name"] = tool_call.function.name;
    item["arguments"] = std::move(args_json);
    out.emplace_back(std::move(item));
  }
  return out;
}

std::string encode_arguments_to_dsml(const nlohmann::ordered_json& tool_call) {
  std::ostringstream oss;
  nlohmann::ordered_json parsed_arguments = nlohmann::ordered_json::object();
  const nlohmann::ordered_json* arguments = &parsed_arguments;
  if (const auto it = tool_call.find("arguments"); it != tool_call.end()) {
    arguments = &*it;
    if (arguments->is_string()) {
      try {
        parsed_arguments =
            nlohmann::json::parse(arguments->get_ref<const std::string&>());
      } catch (const std::exception&) {
        parsed_arguments = nlohmann::ordered_json::object();
      }
      arguments = &parsed_arguments;
    }
  }
  bool first = true;
  for (auto it = arguments->begin(); it != arguments->end(); ++it) {
    if (!first) {
      oss << "\n";
    }
    first = false;
    const nlohmann::ordered_json& value = it.value();
    bool is_string = value.is_string();
    oss << "<" << kDsmlToken << "parameter name=\"" << it.key()
        << "\" string=\"" << (is_string ? "true" : "false") << "\">";
    if (is_string) {
      oss << value.get<std::string>();
    } else {
      oss << to_json(value);
    }
    oss << "</" << kDsmlToken << "parameter>";
  }
  return oss.str();
}

std::string render_tools(const nlohmann::ordered_json& tools) {
  std::vector<std::string> schemas;
  schemas.reserve(tools.size());
  for (const nlohmann::ordered_json& tool : tools) {
    if (const auto function = tool.find("function"); function != tool.end()) {
      schemas.emplace_back(to_json(*function));
    }
  }
  return absl::StrReplaceAll(std::string(kToolsSystemTemplate),
                             {{"{tool_schemas}", absl::StrJoin(schemas, "\n")},
                              {"{dsml_token}", kDsmlToken},
                              {"{thinking_start_token}", kThinkingStartToken},
                              {"{thinking_end_token}", kThinkingEndToken}});
}

int32_t find_last_user_index(const nlohmann::ordered_json& messages) {
  for (int32_t idx = static_cast<int32_t>(messages.size()) - 1; idx >= 0;
       --idx) {
    const nlohmann::ordered_json& message = messages[idx];
    std::string role = message.value("role", "");
    if (role == kRoleUser || role == kRoleDeveloper) {
      return idx;
    }
  }
  return -1;
}

void append_user_message(std::string& prompt, const std::string& content) {
  absl::StrAppend(&prompt, "<｜User｜>", content, "<｜Assistant｜>");
}

std::string render_assistant_block(const std::string& reasoning,
                                   const std::string& content,
                                   const std::string& tool_calls) {
  return absl::StrReplaceAll(std::string(kAssistantMessageTemplate),
                             {{"{reasoning}", reasoning},
                              {"{content}", content},
                              {"{tool_calls}", tool_calls}});
}

std::string render_assistant_tool_calls(
    const nlohmann::ordered_json& tool_calls) {
  if (tool_calls.empty()) {
    return "";
  }
  std::vector<std::string> chunks;
  chunks.reserve(tool_calls.size());
  for (const nlohmann::ordered_json& tool_call : tool_calls) {
    std::string invoke = absl::StrReplaceAll(
        std::string(kToolCallTemplate),
        {{"{dsml_token}", kDsmlToken},
         {"{name}", tool_call.value("name", "")},
         {"{arguments}", encode_arguments_to_dsml(tool_call)}});
    chunks.emplace_back(std::move(invoke));
  }
  std::string rendered =
      absl::StrReplaceAll(std::string(kToolCallsTemplate),
                          {{"{dsml_token}", kDsmlToken},
                           {"{tool_calls}", absl::StrJoin(chunks, "\n")}});
  return "\n\n" + rendered;
}

std::string render_response_format(
    const nlohmann::ordered_json& response_format) {
  return absl::StrReplaceAll(std::string(kResponseFormatTemplate),
                             {{"{schema}", to_json(response_format)}});
}

std::string get_text_content(const Message::Content& content) {
  if (std::holds_alternative<std::string>(content)) {
    return std::get<std::string>(content);
  }
  return "";
}

// Always insert a new system message at index 0 with tools,
// matching the Python behavior where existing system messages are kept
// separately (tools section comes before system content).
nlohmann::ordered_json normalize_messages(
    const ChatMessages& messages,
    const std::vector<xllm::JsonTool>& tools,
    size_t& prompt_capacity) {
  nlohmann::ordered_json out = nlohmann::ordered_json::array();
  out.get_ref<nlohmann::ordered_json::array_t&>().reserve(
      messages.size() + (tools.empty() ? 0 : 1));
  for (const Message& message : messages) {
    nlohmann::ordered_json item;
    item["role"] = message.role;
    item["content"] = get_text_content(message.content);
    // Include protocol markers in addition to the input payload. Schema/DSML
    // escaping can grow further; this is an estimate, not an output bound.
    prompt_capacity +=
        item["content"].get_ref<const std::string&>().size() + 128;
    if (message.reasoning_content.has_value()) {
      item["reasoning"] = message.reasoning_content.value();
      prompt_capacity += message.reasoning_content->size();
    }
    if (message.tool_calls.has_value()) {
      item["tool_calls"] = tool_calls_from_openai_format(
          message.tool_calls.value(), prompt_capacity);
    }
    out.emplace_back(std::move(item));
  }
  if (!tools.empty()) {
    nlohmann::ordered_json tools_json = nlohmann::ordered_json::array();
    tools_json.get_ref<nlohmann::ordered_json::array_t&>().reserve(
        tools.size());
    for (const xllm::JsonTool& tool : tools) {
      nlohmann::ordered_json openai_tool;
      openai_tool["type"] = "function";
      nlohmann::ordered_json function;
      function["name"] = tool.function.name;
      function["description"] = tool.function.description;
      function["parameters"] = tool.function.parameters;
      if (tool.function.defer_loading.has_value()) {
        function["defer_loading"] = *tool.function.defer_loading;
      }
      openai_tool["function"] = std::move(function);
      tools_json.emplace_back(std::move(openai_tool));
    }

    nlohmann::ordered_json system_message;
    system_message["role"] = kRoleSystem;
    system_message["tools"] = std::move(tools_json);
    out.insert(out.begin(), std::move(system_message));
  }
  return out;
}

nlohmann::ordered_json drop_thinking_messages(nlohmann::ordered_json messages,
                                              int32_t last_user_index) {
  nlohmann::ordered_json output = nlohmann::ordered_json::array();
  output.get_ref<nlohmann::ordered_json::array_t&>().reserve(messages.size());
  for (int32_t idx = 0; idx < static_cast<int32_t>(messages.size()); ++idx) {
    nlohmann::ordered_json& message = messages[idx];
    std::string role = message.value("role", "");
    if (role == kRoleUser || role == kRoleSystem || role == kRoleTool ||
        idx >= last_user_index) {
      output.emplace_back(std::move(message));
      continue;
    }
    if (role == kRoleAssistant) {
      message.erase("reasoning");
      output.emplace_back(std::move(message));
    }
  }
  return output;
}

std::string render_message(const nlohmann::ordered_json& messages,
                           int32_t index,
                           int32_t last_user_idx,
                           int32_t& previous_non_tool_idx,
                           const std::string& thinking_mode) {
  if (index < 0 || index >= static_cast<int32_t>(messages.size())) {
    LOG(FATAL) << "Message index out of range";
  }
  if (thinking_mode != kThinkingModeThinking &&
      thinking_mode != kThinkingModeChat) {
    LOG(FATAL) << "Invalid thinking mode";
  }

  std::string prompt;
  const nlohmann::ordered_json& msg = messages[index];
  std::string role = msg.value("role", "");
  // Consecutive results share the preceding non-tool message. Reuse the role
  // already read for rendering instead of looking it up again in apply().
  if (role != kRoleTool) {
    previous_non_tool_idx = index;
  }
  const std::string empty;
  const auto content_it = msg.find("content");
  const std::string& content = content_it == msg.end()
                                   ? empty
                                   : content_it->get_ref<const std::string&>();

  const auto tools = msg.find("tools");
  const bool has_tools =
      tools != msg.end() && tools->is_array() && !tools->empty();
  const auto response_format = msg.find("response_format");
  const bool has_response_format =
      response_format != msg.end() && !response_format->is_null();

  if (role == kRoleSystem) {
    prompt += content;
    if (has_tools) {
      prompt += "\n\n" + render_tools(*tools);
    }
    if (has_response_format) {
      prompt += "\n\n" + render_response_format(*response_format);
    }
    return prompt;
  }

  if (role == kRoleDeveloper) {
    if (content.empty()) {
      LOG(FATAL) << "Developer message content is empty";
    }
    std::string developer_content;
    if (has_tools) {
      developer_content += "\n\n" + render_tools(*tools);
    }
    if (has_response_format) {
      developer_content += "\n\n" + render_response_format(*response_format);
    }
    developer_content += "\n\n# The user's message is: " + content;
    append_user_message(prompt, developer_content);
    if (index == last_user_idx && thinking_mode == kThinkingModeThinking) {
      prompt += kThinkingStartToken;
    } else {
      prompt += kThinkingEndToken;
    }
    return prompt;
  }

  if (role == kRoleUser) {
    append_user_message(prompt, content);
    if (index == last_user_idx && thinking_mode == kThinkingModeThinking) {
      prompt += kThinkingStartToken;
    } else {
      prompt += kThinkingEndToken;
    }
    return prompt;
  }

  if (role == kRoleTool) {
    const int32_t prev_assistant_idx = previous_non_tool_idx;
    if (prev_assistant_idx < 0 ||
        messages[prev_assistant_idx].value("role", "") != kRoleAssistant) {
      LOG(FATAL) << "Tool message does not follow assistant";
    }
    const nlohmann::ordered_json& assistant_message =
        messages[prev_assistant_idx];
    if (!assistant_message.contains("tool_calls") ||
        !assistant_message["tool_calls"].is_array()) {
      LOG(FATAL) << "Missing assistant tool calls for tool output";
    }
    int32_t tool_call_order = index - prev_assistant_idx;
    int32_t total_tool_calls =
        static_cast<int32_t>(assistant_message["tool_calls"].size());
    if (tool_call_order <= 0 || tool_call_order > total_tool_calls) {
      LOG(FATAL) << "Invalid tool call order";
    }
    if (tool_call_order == 1) {
      prompt += "\n\n<function_results>";
    }
    absl::StrAppend(&prompt, "\n<result>", content, "</result>");
    if (tool_call_order == total_tool_calls) {
      prompt += "\n</function_results>";
      if (index >= last_user_idx && thinking_mode == kThinkingModeThinking) {
        prompt += "\n\n";
        prompt += kThinkingStartToken;
      } else {
        prompt += "\n\n";
        prompt += kThinkingEndToken;
      }
    }
    return prompt;
  }

  if (role == kRoleAssistant) {
    std::string thinking_part;
    std::string tool_calls_content;
    const auto tool_calls = msg.find("tool_calls");
    const bool has_tool_calls = tool_calls != msg.end() &&
                                tool_calls->is_array() && !tool_calls->empty();
    if (has_tool_calls) {
      tool_calls_content = render_assistant_tool_calls(*tool_calls);
    }
    if (thinking_mode == kThinkingModeThinking && index > last_user_idx) {
      const auto reasoning_it = msg.find("reasoning");
      const std::string& reasoning =
          reasoning_it == msg.end()
              ? empty
              : reasoning_it->get_ref<const std::string&>();
      if (reasoning.empty() && !has_tool_calls) {
        LOG(FATAL) << "Thinking mode assistant message must contain "
                      "reasoning/tool_calls";
      }
      thinking_part = reasoning + kThinkingEndToken;
    }
    bool is_prefix = msg.contains("prefix") && msg["prefix"].is_boolean() &&
                     msg["prefix"].get<bool>();
    if (!has_tool_calls && is_prefix) {
      prompt += content;
    } else {
      prompt +=
          render_assistant_block(thinking_part, content, tool_calls_content);
    }
    return prompt;
  }

  LOG(FATAL) << "Unknown role: " + role;
}

}  // namespace

DeepseekV32ChatTemplate::DeepseekV32ChatTemplate(std::string bos_token)
    : bos_token_(bos_token.empty() ? kBosToken : std::move(bos_token)) {}

std::optional<std::string> DeepseekV32ChatTemplate::apply(
    const ChatMessages& messages) const {
  return apply(messages, {}, nlohmann::ordered_json::object());
}

std::optional<std::string> DeepseekV32ChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<JsonTool>& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  try {
    size_t prompt_capacity = bos_token_.size();
    nlohmann::ordered_json normalized =
        normalize_messages(messages, tools, prompt_capacity);
    std::string thinking_mode = get_thinking_mode(chat_template_kwargs);

    // Only drop thinking when the last message is
    // from user, matching vLLM:
    // drop_thinking = messages[-1]["role"] == "user"
    bool drop_thinking = false;
    if (!normalized.empty()) {
      std::string last_role = normalized.back().value("role", "");
      drop_thinking = (last_role == kRoleUser);
    }
    if (thinking_mode == kThinkingModeThinking && drop_thinking) {
      const int32_t last_user_index = find_last_user_index(normalized);
      normalized =
          drop_thinking_messages(std::move(normalized), last_user_index);
    }

    const int32_t last_user_idx = find_last_user_index(normalized);
    std::string prompt = bos_token_;
    prompt.reserve(prompt_capacity);
    int32_t previous_non_tool_idx = -1;
    for (int32_t idx = 0; idx < static_cast<int32_t>(normalized.size());
         ++idx) {
      prompt += render_message(
          normalized, idx, last_user_idx, previous_non_tool_idx, thinking_mode);
    }
    return prompt;
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to apply DeepSeek V3.2 native template: " << e.what();
    return std::nullopt;
  }
}

}  // namespace xllm

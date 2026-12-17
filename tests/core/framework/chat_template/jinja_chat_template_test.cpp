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

#include <gtest/gtest.h>

#include <ctime>
#include <future>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "framework/chat_template/rust_chat_template.h"
#include "framework/tokenizer/tokenizer_args.h"

namespace xllm {
namespace {

// Qwen2.5's published template: supports system messages, tools, tool calls
// and tool responses natively, and renders tool-call arguments with `tojson`.
constexpr char kQwen25ChatTemplate[] = R"JINJA({%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content %}
            {{- '\n' + message.content }}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\n<tool_call>\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
)JINJA";

TEST(RustChatTemplate, MergesSystemInstructionsOnlyWhenUnsupported) {
  TokenizerArgs args;
  args.chat_template(
      "{% for m in messages %}{% if m.role == 'system' %}"
      "{{ raise_exception('system unsupported') }}{% endif %}"
      "{{ m.role }}:{{ m.content }}|{% endfor %}");
  const RustChatTemplate renderer(args);
  EXPECT_EQ(renderer.apply({{"system", "be brief"},
                            {"system", "in French"},
                            {"user", "hello"},
                            {"assistant", "salut"}}),
            "user:be brief\nin French\nhello|assistant:salut|");
  EXPECT_EQ(renderer.apply({{"user", "hello"}}), "user:hello|");
}

TEST(RustChatTemplate, RejectsMalformedToolArgumentsInEngine) {
  TokenizerArgs args;
  args.chat_template(
      "{{ messages[0].tool_calls[0].function.arguments | tojson }}");
  const RustChatTemplate renderer(args);
  ChatMessages messages = {{"assistant", ""}};
  messages[0].tool_calls =
      Message::ToolCallVec{{"id", "function", {"weather", "{bad"}}};
  EXPECT_FALSE(renderer.apply(messages).has_value());
  messages[0].tool_calls->front().function.arguments = "[]";
  EXPECT_FALSE(renderer.apply(messages).has_value());
}

TEST(RustChatTemplate, AdaptsToolsAndParallelHistoryForUserAssistantTemplates) {
  TokenizerArgs args;
  args.chat_template(
      "{% for m in messages if m.role in ['user', 'assistant'] %}"
      "{{ m.role }}:{{ m.content }}|{% endfor %}");
  const RustChatTemplate renderer(args);
  ChatMessages messages = {{"system", "be brief"},
                           {"user", "weather?"},
                           {"assistant", "checking"},
                           {"tool", "18C"},
                           {"tool", "20C"}};
  messages[2].tool_calls = Message::ToolCallVec{
      {"id1", "function", {"weather", R"({"city":"Paris"})"}},
      {"id2", "function", {"weather", R"({"city":"Rome"})"}}};
  messages[3].tool_call_id = "id2";
  messages[4].tool_call_id = "id1";
  const std::vector<JsonTool> tools = {
      {"function",
       JsonFunction("weather", "Get the temperature", {{"type", "object"}})}};
  const auto prompt = renderer.apply(messages, tools, {});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_TRUE(prompt->starts_with("user:be brief\n\nYou can call"));
  EXPECT_NE(prompt->find("Get the temperature"), std::string::npos);
  EXPECT_NE(prompt->find("Example tool call syntax:"), std::string::npos);
  EXPECT_NE(prompt->find("\nweather?|assistant:"), std::string::npos);
  EXPECT_TRUE(prompt->ends_with(R"(|assistant:{
  "tool_calls": [
    {
      "name": "weather",
      "arguments": {
        "city": "Paris"
      },
      "id": "id1"
    },
    {
      "name": "weather",
      "arguments": {
        "city": "Rome"
      },
      "id": "id2"
    }
  ],
  "content": "checking"
}|user:{
  "tool_response": {
    "content": "18C",
    "tool_call_id": "id2"
  }
}|user:{
  "tool_response": {
    "content": "20C",
    "tool_call_id": "id1"
  }
}|)"));
  EXPECT_EQ(renderer.apply({{"user", "next"}}), "user:next|");
}

TEST(RustChatTemplate, AdaptsOnlyUnsupportedToolResponses) {
  TokenizerArgs args;
  ChatMessages messages = {
      {"user", "weather?"}, {"assistant", ""}, {"tool", "18C"}};
  messages[1].tool_calls = Message::ToolCallVec{
      {"id1", "function", {"weather", R"({"city":"Paris"})"}}};
  messages[2].tool_call_id = "id1";
  args.chat_template(
      "{% for m in messages if m.role != 'tool' %}{{ m.role }}:{{ m.content }}"
      "{% for c in m.tool_calls %}{{ c.function.name }}={{ "
      "c.function.arguments | tojson }}"
      "{% endfor %}|{% endfor %}");
  const auto result = RustChatTemplate(args).apply(messages);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result,
            "user:weather?|assistant:weather={\"city\": \"Paris\"}|user:{\n"
            "  \"tool_response\": {\n    \"content\": \"18C\",\n"
            "    \"tool_call_id\": \"id1\"\n  }\n}|");
}

TEST(RustChatTemplate, WrapsPlainTextWithoutReorderingMedia) {
  TokenizerArgs args;
  args.chat_template(
      "{% for m in messages %}{% for p in m.content %}"
      "{% if p.type == 'text' %}{{ p.text }}"
      "{% elif p.image and p.image_url %}<image>{% endif %}"
      "{% endfor %}|{% endfor %}");
  const RustChatTemplate renderer(args);
  const MMContentVec parts = {{"text", std::string("before")},
                              {"image_url", ImageURL{}},
                              {"text", std::string("after")}};
  EXPECT_EQ(renderer.apply({{"system", "be brief"},
                            {"user", parts},
                            {"assistant", MMContentVec{}}}),
            "be brief|before<image>after||");
  EXPECT_EQ(renderer.apply({{"user", "plain"}}), "plain|");
}

TEST(RustChatTemplate, QwenRendersStructuredCallsAndToolResponsesDirectly) {
  TokenizerArgs args;
  args.chat_template(kQwen25ChatTemplate);
  ChatMessages messages = {{"system", "be brief"},
                           {"user", "weather?"},
                           {"assistant", ""},
                           {"tool", "18C"}};
  messages[2].tool_calls = Message::ToolCallVec{
      {"id1", "function", {"weather", R"({"city":"Paris"})"}}};
  messages[3].tool_call_id = "id1";
  EXPECT_EQ(RustChatTemplate(args).apply(messages),
            "<|im_start|>system\nbe brief<|im_end|>\n"
            "<|im_start|>user\nweather?<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n"
            "{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n"
            "</tool_call><|im_end|>\n<|im_start|>user\n"
            "<tool_response>\n18C\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n");
}

TEST(RustChatTemplate, DefinesTemplateGlobals) {
  const std::string template_str =
      "{{ bos_token }}"
      "{% for message in messages %}"
      "{{ message['role'] + ': ' + message['content'] }}{{ eos_token }}"
      "{% endfor %}"
      "{{ strftime_now('%Y') }}|{{ mode }}";
  const ChatMessages messages = {{"system", "be brief"}, {"user", "hello"}};
  const nlohmann::ordered_json kwargs = {{"mode", "fast"}};

  TokenizerArgs args;
  args.chat_template(template_str);
  args.bos_token("<s>");
  args.eos_token("</s>");
  RustChatTemplate template_(args);

  auto result = template_.apply(messages, {}, kwargs);
  ASSERT_TRUE(result.has_value());

  const std::time_t now = std::time(nullptr);
  char year[8];
  std::strftime(year, sizeof(year), "%Y", std::localtime(&now));
  EXPECT_EQ(
      result.value(),
      std::string("<s>system: be brief</s>user: hello</s>") + year + "|fast");
}

TEST(RustChatTemplate, ConcurrentRendersKeepRequestContextsIndependent) {
  TokenizerArgs args;
  args.chat_template(
      "{{ strftime_now('%Y') }}|{{ mode }}|"
      "{% for message in messages %}{{ message['content'] }}{% endfor %}"
      "|{{ strftime_now('%Y') }}");
  const RustChatTemplate encoder(args);
  constexpr int32_t kWorkerCount = 8;
  constexpr int32_t kRenderCount = 32;
  std::vector<std::future<bool>> renders;
  renders.reserve(kWorkerCount);
  for (int32_t worker = 0; worker < kWorkerCount; ++worker) {
    renders.emplace_back(std::async(std::launch::async, [&encoder, worker] {
      const std::string request = "request-" + std::to_string(worker);
      const nlohmann::ordered_json kwargs = {{"mode", request}};
      ChatMessages messages;
      messages.emplace_back("system", "shared");
      messages.emplace_back("user", request);
      for (int32_t iteration = 0; iteration < kRenderCount; ++iteration) {
        const auto result = encoder.apply(messages, {}, kwargs);
        if (!result.has_value()) {
          return false;
        }
        const size_t separator = result->find('|');
        if (separator == std::string::npos) {
          return false;
        }
        const std::string year = result->substr(0, separator);
        if (year.empty() || *result != year + "|" + request + "|shared" +
                                           request + "|" + year) {
          return false;
        }
      }
      return true;
    }));
  }
  for (auto& render : renders) {
    EXPECT_TRUE(render.get());
  }
}

TEST(RustChatTemplate, OpenChatModel) {
  // clang-format off
  const std::string template_str =
      "<s>"
      "{% for message in messages %}"
        "{{ 'GPT4 Correct ' + message['role'] + ': ' + message['content'] + '<|end_of_turn|>'}}"
      "{% endfor %}"
      "{% if add_generation_prompt %}{{ 'GPT4 Correct Assistant:' }}{% endif %}";

  const ChatMessages messages = {
      {"system", "you are a helpful assistant."},
      {"user", "hi"},
      {"assistant", "what i can do for you?"},
      {"user", "how are you?"}};
  const std::string expected =
    "<s>"
    "GPT4 Correct system: you are a helpful assistant.<|end_of_turn|>"
    "GPT4 Correct user: hi<|end_of_turn|>"
    "GPT4 Correct assistant: what i can do for you?<|end_of_turn|>"
    "GPT4 Correct user: how are you?<|end_of_turn|>"
    "GPT4 Correct Assistant:";
  // clang-format on

  TokenizerArgs args;
  args.chat_template(template_str);
  args.bos_token("");
  args.eos_token("<|end_of_turn|>");
  RustChatTemplate template_(args);
  auto result = template_.apply(messages);
  ASSERT_TRUE(result.has_value());

  EXPECT_EQ(result.value(), expected);
}

TEST(RustChatTemplate, AppliesChatTemplateKwargs) {
  const std::string template_str =
      "{% if enable_thinking %}<think>{% endif %}"
      "{% for message in messages %}"
      "{{ message['role'] + ': ' + message['content'] }}"
      "{% endfor %}"
      "{% if not enable_thinking %}<no_think>{% endif %}";

  const ChatMessages messages = {{"user", "describe this image"}};
  nlohmann::ordered_json chat_template_kwargs = {{"enable_thinking", false}};

  TokenizerArgs args;
  args.chat_template(template_str);
  args.bos_token("");
  args.eos_token("");
  RustChatTemplate template_(args);
  auto result = template_.apply(messages, {}, chat_template_kwargs);
  ASSERT_TRUE(result.has_value());

  EXPECT_EQ(result.value(), "user: describe this image<no_think>");
}

TEST(RustChatTemplate, ReportsRenderedGenerationMode) {
  const std::string template_str =
      "{% if enable_thinking %}<think>{% else %}</think>{% endif %}";
  ChatMessages messages;
  messages.emplace_back("user", "hello");
  TokenizerArgs args;
  args.chat_template(template_str);
  args.bos_token("");
  args.eos_token("");
  RustChatTemplate template_(args);

  const std::vector<JsonTool> tools;
  auto reasoning = template_.apply_with_generation_mode(
      messages, tools, nlohmann::ordered_json{{"enable_thinking", true}});
  ASSERT_TRUE(reasoning.has_value());
  EXPECT_EQ(reasoning->generation_mode, ChatTemplateGenerationMode::REASONING);

  auto chat = template_.apply_with_generation_mode(
      messages, tools, nlohmann::ordered_json{{"enable_thinking", false}});
  ASSERT_TRUE(chat.has_value());
  EXPECT_EQ(chat->generation_mode, ChatTemplateGenerationMode::CHAT);

  args.chat_template("assistant:");
  RustChatTemplate unknown_template(args);
  auto unknown = unknown_template.apply_with_generation_mode(
      messages, tools, nlohmann::ordered_json::object());
  ASSERT_TRUE(unknown.has_value());
  EXPECT_EQ(unknown->generation_mode, ChatTemplateGenerationMode::UNKNOWN);
}

TEST(ChatTemplate, ClassifiesTerminalGenerationMarkers) {
  EXPECT_EQ(ChatTemplate::generation_mode_from_prompt("prefix <think>\n"),
            ChatTemplateGenerationMode::REASONING);
  EXPECT_EQ(ChatTemplate::generation_mode_from_prompt("prefix </think>\t"),
            ChatTemplateGenerationMode::CHAT);
  EXPECT_EQ(ChatTemplate::generation_mode_from_prompt("prefix"),
            ChatTemplateGenerationMode::UNKNOWN);
}

TEST(RustChatTemplate, SupportsUndefinedTests) {
  // Qwen3.8 uses both forms for optional chat-template arguments. Quoted text
  // must remain unchanged while executable Jinja expressions are normalized.
  const std::string template_str =
      "plain text: value is undefined|"
      "{{ 'quoted value is undefined' }}|"
      "{% if enable_thinking is undefined %}default"
      "{% else %}configured{% endif %}|"
      "{% if enable_thinking is not undefined %}present"
      "{% else %}missing{% endif %}";

  const ChatMessages messages = {{"user", "hello"}};
  TokenizerArgs args;
  args.chat_template(template_str);
  args.bos_token("");
  args.eos_token("");
  RustChatTemplate template_(args);

  auto default_result = template_.apply(messages);
  ASSERT_TRUE(default_result.has_value());
  EXPECT_EQ(default_result.value(),
            "plain text: value is undefined|quoted value is undefined|default|"
            "missing");

  const nlohmann::ordered_json kwargs = {{"enable_thinking", false}};
  auto configured_result = template_.apply(messages, {}, kwargs);
  ASSERT_TRUE(configured_result.has_value());
  EXPECT_EQ(configured_result.value(),
            "plain text: value is undefined|quoted value is undefined|"
            "configured|present");
}

TEST(RustChatTemplate, PreservesGlmToolResponses) {
  const std::string template_str = R"JINJA(
{%- macro is_list_of_outputs(m) -%}
  {%- if m.content and m.content.0.output is defined -%}1{%- endif -%}
{%- endmacro -%}
{%- for m in messages -%}
  {%- if m.role == 'tool' -%}
    {{- '<|observation|><tool_response>' -}}
    {%- if is_list_of_outputs(m) -%}
      {%- for item in m.content -%}{{- item.output -}}{%- endfor -%}
    {%- else -%}{{- m.content -}}{%- endif -%}
    {{- '</tool_response>' -}}
  {%- elif m.tool_calls -%}
    {%- for call in m.tool_calls -%}
      {{- call.function.name -}}{{- call.function.arguments | tojson -}}
    {%- endfor -%}
  {%- else -%}{{- m.content -}}{%- endif -%}
{%- endfor -%}
)JINJA";
  TokenizerArgs args;
  args.chat_template(template_str);
  RustChatTemplate template_(args);
  const ChatMessages string_messages = {{"tool", "Paris is sunny."}};
  auto string_result = template_.apply(string_messages);
  ASSERT_TRUE(string_result.has_value());
  EXPECT_EQ(*string_result,
            "<|observation|><tool_response>Paris is sunny.</tool_response>");

  const nlohmann::ordered_json list_messages = {
      {{"role", "tool"},
       {"content", {{{"output", "Paris "}}, {{"output", "is sunny."}}}}}};
  MiniJinjaRenderer renderer(template_str, "", "", "");
  MiniJinjaInputs inputs;
  inputs.json_messages(list_messages);
  const auto tools = nlohmann::ordered_json::array();
  inputs.json("tools", tools);
  auto list_result = renderer.render(std::move(inputs), {});
  ASSERT_TRUE(list_result.has_value());
  EXPECT_EQ(*list_result, *string_result);

  std::string bracket_template = template_str;
  bracket_template.replace(bracket_template.find(".0."), 3, "[0].");
  args.chat_template(bracket_template);
  RustChatTemplate bracket(args);
  EXPECT_EQ(bracket.apply(string_messages), string_result);
  MiniJinjaRenderer bracket_renderer(bracket_template, "", "", "");
  MiniJinjaInputs bracket_inputs;
  bracket_inputs.json_messages(list_messages);
  bracket_inputs.json("tools", tools);
  EXPECT_EQ(bracket_renderer.render(std::move(bracket_inputs), {}),
            list_result);

  args.chat_template(
      "m.content.0.output is defined|"
      "{{ 'm.content.0.output is defined' }}");
  RustChatTemplate literal_template(args);
  auto literal_result = literal_template.apply(string_messages);
  ASSERT_TRUE(literal_result.has_value());
  EXPECT_EQ(*literal_result,
            "m.content.0.output is defined|m.content.0.output is defined");
}

TEST(RustChatTemplate, PreservesDeferredToolMetadata) {
  TokenizerArgs args;
  args.chat_template(kQwen25ChatTemplate);
  RustChatTemplate chat_template(args);
  const ChatMessages messages = {Message("user", "hello")};
  JsonTool tool;
  tool.function.name = "search";
  tool.function.parameters = {{"type", "object"}};
  tool.function.defer_loading = true;
  const std::vector<JsonTool> tools = {tool};
  const auto prompt =
      chat_template.apply(messages, tools, nlohmann::ordered_json::object());
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("\"defer_loading\": true"), std::string::npos);
}

}  // namespace
}  // namespace xllm

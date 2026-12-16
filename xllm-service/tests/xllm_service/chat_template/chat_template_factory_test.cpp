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

#include "chat_template/chat_template_factory.h"

#include <gtest/gtest.h>

#include "chat_template/chat_template.h"
#include "chat_template/jinja_chat_template.h"
#include "tokenizer/tokenizer_args.h"

namespace xllm_service {
namespace {

constexpr char kGlm53Template[] =
    "[gMASK]<sop>{% set effective_reasoning_effort = 'high' %}"
    "{% macro is_list_of_outputs(m) %}{% endmacro %}";

TokenizerArgs make_v4_args() {
  TokenizerArgs args;
  args.bos_token("<｜begin▁of▁sentence｜>");
  return args;
}

TEST(ChatTemplateFactory, DeepseekModelsIgnoreTheCheckpointTemplate) {
  TokenizerArgs args;
  args.chat_template("{{ invalid Jinja").bos_token("<custom-bos>");
  for (const char* type : {"deepseek_v32", "deepseek_v4", "deepseek_v41"}) {
    const auto tmpl = create_chat_template(args, type);
    EXPECT_FALSE(tmpl->encode_add_special_tokens());
    EXPECT_EQ(tmpl->apply({{"user", "Hello"}}, {}, {{"thinking", false}}),
              "<custom-bos><｜User｜>Hello<｜Assistant｜></think>");
  }
}

TEST(ChatTemplateFactory, Glm53UsesNativeOnlyForMatchingCheckpoints) {
  TokenizerArgs args;
  args.chat_template(kGlm53Template);
  const auto native = create_chat_template(args, "glm_moe_dsa");
  EXPECT_FALSE(native->encode_add_special_tokens());
  EXPECT_EQ(native->apply({{"user", "Q"}}, {}, {}),
            "[gMASK]<sop><|system|>Reasoning Effort: "
            "Max<|user|>Q<|assistant|><think>");
  args.chat_template("jinja:{{ messages[0].content }}");
  for (const char* type : {"glm_moe_dsa", "qwen3", ""}) {
    const auto tmpl = create_chat_template(args, type);
    EXPECT_TRUE(tmpl->encode_add_special_tokens());
    EXPECT_EQ(tmpl->apply({{"user", "Q"}}, {}, {}), "jinja:Q");
  }
}

TEST(ChatTemplateFactory, Glm53PreservesParallelHistoryAfterInvalidArguments) {
  TokenizerArgs args;
  args.chat_template(kGlm53Template);
  ChatMessages messages = {{"user", "check both"},
                           {"assistant", ""},
                           {"tool", "noon"},
                           {"tool", "unknown"},
                           {"user", "continue"}};
  messages[1].tool_calls =
      Message::ToolCallVec{{"a", "function", {"weather", ""}},
                           {"b", "function", {"time", R"({"city":"Paris"})"}}};
  messages[2].tool_call_id = "b";
  messages[3].tool_call_id = "a";

  for (const char* type : {"glm_moe_dsa", "glm5_3_flash"}) {
    SCOPED_TRACE(type);
    const auto tmpl = create_chat_template(args, type);
    ASSERT_FALSE(tmpl->encode_add_special_tokens());
    for (const char* raw : {"{bad", "[]", "42", "null"}) {
      SCOPED_TRACE(raw);
      messages[1].tool_calls->front().function.arguments = raw;
      EXPECT_EQ(tmpl->apply(messages, {}, {}),
                "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>check both"
                "<|assistant|><think></think><tool_call>weather</tool_call>"
                "<tool_call>time<arg_key>city</arg_key><arg_value>Paris"
                "</arg_value></tool_call><|observation|>"
                "<tool_response>unknown</tool_response>"
                "<tool_response>noon</tool_response>"
                "<|user|>continue<|assistant|><think>");
    }
  }
}

TEST(ChatTemplateFactory, Glm53FlashPreservesMediaInDeveloperInstructions) {
  const Message::MMContentVec parts = {{"image_url"}, {"text", "B"}};
  const auto tmpl = create_chat_template(TokenizerArgs{}, "glm5_3_flash");
  EXPECT_EQ(tmpl->apply({{"system", "A"},
                         {"developer", parts},
                         {"developer", "C"},
                         {"user", "Q"}},
                        {},
                        {}),
            "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>A"
            "<|begin_of_image|><|image|><|end_of_image|>B\n\nC"
            "<|user|>Q<|assistant|><think>");
}

TEST(ChatTemplateFactory, Glm53FlashPreservesMediaOrder) {
  const Message::MMContentVec parts = {
      {"text", "A"}, {"image_url"}, {"text", "B"}};
  const auto tmpl = create_chat_template(TokenizerArgs{}, "glm5_3_flash");
  EXPECT_FALSE(tmpl->encode_add_special_tokens());
  EXPECT_EQ(
      tmpl->apply({{"user", parts}}, {}, {}),
      "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>"
      "A<|begin_of_image|><|image|><|end_of_image|>B<|assistant|><think>");
}

TEST(DeepseekV4ChatTemplate, PlainTextMatchesUpstreamGolden) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");

  ChatMessages messages;
  messages.emplace_back("system", "You are a helpful assistant.");
  messages.emplace_back("user", "Hello");

  nlohmann::ordered_json kwargs = {{"thinking", false}};
  auto prompt = tmpl->apply(messages, {}, kwargs);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜>You are a helpful assistant."
            "<｜User｜>Hello<｜Assistant｜></think>");
}

TEST(DeepseekV4ChatTemplate, MMContentVecIsFlattened) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");

  // Adjacent text blocks are flattened (joined by '\n') for the upstream
  // template.
  Message::MMContentVec blocks{Message::MMContent("text", "first"),
                               Message::MMContent("text", "second")};
  ChatMessages messages{Message("user", blocks)};

  nlohmann::ordered_json kwargs = {{"thinking", false}};
  auto prompt = tmpl->apply(messages, {}, kwargs);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜><｜User｜>first\nsecond"
            "<｜Assistant｜></think>");
}

TEST(DeepseekV4ChatTemplate, ToolCallsBlockAndReasoningAreProjected) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");

  ChatMessages messages;
  messages.emplace_back("user", "weather?");

  Message assistant("assistant", "");
  Message::ToolCall call;
  call.id = "call_001";
  call.type = "function";
  call.function.name = "get_weather";
  call.function.arguments = R"({"location":"Beijing"})";
  assistant.tool_calls = Message::ToolCallVec{call};
  assistant.reasoning_content = "Need weather data.";
  messages.push_back(assistant);

  nlohmann::ordered_json kwargs = nlohmann::ordered_json::object();
  kwargs["thinking"] = true;
  auto prompt = tmpl->apply(messages, {}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("<｜DSML｜tool_calls>"), std::string::npos);
  EXPECT_NE(prompt->find("Need weather data.</think>"), std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ToolResultMergesViaToolCallId) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");

  ChatMessages messages;
  messages.emplace_back("user", "weather?");

  Message assistant("assistant", "");
  Message::ToolCall call;
  call.id = "call_001";
  call.type = "function";
  call.function.name = "get_weather";
  call.function.arguments = R"({"location":"Beijing"})";
  assistant.tool_calls = Message::ToolCallVec{call};
  messages.push_back(assistant);

  // Non-empty tool_call_id drives tool-result merging.
  Message tool_msg("tool", R"({"temperature":22})");
  tool_msg.tool_call_id = "call_001";
  messages.push_back(tool_msg);

  nlohmann::ordered_json kwargs = {{"thinking", false}};
  auto prompt = tmpl->apply(messages, {}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("<｜User｜><tool_result>{\"temperature\":22}"
                         "</tool_result><｜Assistant｜></think>"),
            std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ToolsInjectionRendersV4Schema) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");

  ChatMessages messages;
  messages.emplace_back("user", "weather in beijing");

  std::vector<JsonTool> tools;
  JsonTool tool;
  tool.type = "function";
  tool.function.name = "get_weather";
  tool.function.description = "query weather";
  tool.function.parameters = nlohmann::json{
      {"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}};
  tools.push_back(tool);

  auto prompt = tmpl->apply(messages, tools, nlohmann::ordered_json::object());
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("### Available Tool Schemas"), std::string::npos);
  EXPECT_NE(prompt->find("get_weather"), std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ThinkingKwargTogglesThinkBlock) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");

  ChatMessages messages{Message("user", "Hello")};

  nlohmann::ordered_json kwargs = nlohmann::ordered_json::object();
  kwargs["thinking"] = true;
  auto thinking_on = tmpl->apply(messages, {}, kwargs);
  ASSERT_TRUE(thinking_on.has_value());
  EXPECT_NE(thinking_on->find("Reasoning Effort: Absolute maximum"),
            std::string::npos);
  EXPECT_NE(thinking_on->find("<｜User｜>Hello<｜Assistant｜><think>"),
            std::string::npos);

  kwargs["thinking"] = false;
  auto thinking_off = tmpl->apply(messages, {}, kwargs);
  ASSERT_TRUE(thinking_off.has_value());
  EXPECT_EQ(*thinking_off,
            "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>");
}

TEST(DeepseekV4ChatTemplate, BareRequestDefaultsToHighThinking) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");
  ChatMessages messages{Message("user", "Hello")};

  auto prompt = tmpl->apply(messages, {}, nlohmann::ordered_json::object());

  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("Reasoning Effort: Absolute maximum"),
            std::string::npos);
  EXPECT_NE(prompt->find("<｜Assistant｜><think>"), std::string::npos);
}

TEST(DeepseekV4ChatTemplate, MaxEffortWithThinkingAddsMaximumPrefix) {
  const auto tmpl = create_chat_template(make_v4_args(), "deepseek_v4");
  ChatMessages messages{Message("user", "Hello")};

  nlohmann::ordered_json kwargs = {{"thinking", true},
                                   {"reasoning_effort", "max"}};
  auto prompt = tmpl->apply(messages, {}, kwargs);

  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("Reasoning Effort: Beyond maximum"),
            std::string::npos);
  EXPECT_EQ(prompt->find("Reasoning Effort: Absolute maximum"),
            std::string::npos);
  EXPECT_NE(prompt->find("<｜Assistant｜><think>"), std::string::npos);
}

}  // namespace
}  // namespace xllm_service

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

#include "core/framework/chat_template/deepseek_v4_chat_template.h"

#include <gtest/gtest.h>

#include <string>
#include <utility>

#include "core/framework/chat_template/deepseek_v41_chat_template.h"

namespace xllm {
namespace {

Message make_assistant_tool_call(const std::string& content,
                                 const std::string& call_id,
                                 const std::string& function_name,
                                 const std::string& arguments) {
  Message assistant_msg("assistant", content);
  Message::ToolCall tc;
  tc.id = call_id;
  tc.type = "function";
  tc.function.name = function_name;
  tc.function.arguments = arguments;
  assistant_msg.tool_calls = Message::ToolCallVec{tc};
  return assistant_msg;
}

Message make_multi_tool_call() {
  Message assistant_msg("assistant", "");
  Message::ToolCall first;
  first.id = "call_first";
  first.type = "function";
  first.function.name = "first_tool";
  first.function.arguments = R"({"value":1})";

  Message::ToolCall second;
  second.id = "call_second";
  second.type = "function";
  second.function.name = "second_tool";
  second.function.arguments = R"({"value":2})";

  assistant_msg.tool_calls = Message::ToolCallVec{first, second};
  return assistant_msg;
}

TEST(DeepseekV4ChatTemplate, PreservesLastUserThinkingAfterDroppingDeveloper) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  messages.emplace_back("developer", "old instruction");
  messages.emplace_back("user", "hello");

  const nlohmann::ordered_json kwargs = {{"thinking", true},
                                         {"reasoning_effort", "low"}};
  const auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜><think>");
}

TEST(DeepseekV4ChatTemplate, SnapshotsCustomBosToken) {
  std::string bos_token = "<custom-bos>";
  const DeepseekV4ChatTemplate encoder(bos_token);
  bos_token = "<changed-bos>";
  ChatMessages messages;
  messages.emplace_back("user", "hello");

  const auto prompt = encoder.apply(
      messages, /*json_tools=*/{}, nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(*prompt, "<custom-bos><｜User｜>hello<｜Assistant｜></think>");
}

TEST(DeepseekV4ChatTemplate, RendersHistoryWithoutUserMessages) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  constexpr int32_t kMessageCount = 64;
  messages.reserve(kMessageCount);
  std::string expected = "<｜begin▁of▁sentence｜>";
  for (int32_t idx = 0; idx < kMessageCount; ++idx) {
    messages.emplace_back("system", "instruction");
    expected += "instruction";
  }

  const auto prompt = encoder.apply(
      messages, /*json_tools=*/{}, nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(*prompt, expected);
}

TEST(DeepseekV4ChatTemplate, PreservesLongPayloadBytesAndLiteralPlaceholders) {
  const DeepseekV4ChatTemplate encoder;
  const std::string literals =
      "中文🙂{content}{thinking_content}{reasoning}{tool_calls}{dsml_token}";
  const std::string system_content =
      std::string(64 * 1024, 's') + '\0' + literals;
  const std::string user_content =
      std::string(64 * 1024, 'u') + '\0' + literals;
  const std::string assistant_content =
      std::string(64 * 1024, 'a') + '\0' + literals;
  const std::string reasoning_content =
      std::string(128 * 1024, 'r') + '\0' + literals;
  ChatMessages messages;
  messages.reserve(3);
  messages.emplace_back("system", system_content);
  messages.emplace_back("user", user_content);
  Message assistant("assistant", assistant_content);
  assistant.reasoning_content = reasoning_content;
  messages.emplace_back(std::move(assistant));

  for (const bool thinking : {false, true}) {
    SCOPED_TRACE(thinking);
    const nlohmann::ordered_json kwargs = {{"thinking", thinking},
                                           {"reasoning_effort", "low"}};
    const auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
    ASSERT_TRUE(prompt.has_value());
    const std::string expected =
        std::string("<｜begin▁of▁sentence｜>") + system_content + "<｜User｜>" +
        user_content + "<｜Assistant｜>" +
        (thinking ? "<think>" + reasoning_content + "</think>" : "</think>") +
        assistant_content + "<｜end▁of▁sentence｜>";
    EXPECT_EQ(*prompt, expected);
  }
}

TEST(DeepseekV4ChatTemplate, BasicChatModeUserMessage) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("system", "You are a helpful assistant.");
  messages.emplace_back("user", "Hello");

  // Chat mode has to be asked for explicitly: an absent thinking flag now
  // means thinking. See BareRequestDefaultsToThinkingWithHighEffort.
  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = false;
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜>You are a helpful assistant."
            "<｜User｜>Hello<｜Assistant｜></think>");
}

// A request carrying no thinking flag at all defaults to thinking with the
// "high" effort tier, matching vLLM's DeepSeek-V4 tokenizer wrapper
// (thinking_enabled = True when neither "thinking" nor "enable_thinking" is
// present, then reasoning_effort = "high").
TEST(DeepseekV4ChatTemplate, BareRequestDefaultsToThinkingWithHighEffort) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "Hello");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("Reasoning Effort: Absolute maximum"),
            std::string::npos);
  EXPECT_EQ(prompt->find("Reasoning Effort: Beyond maximum"),
            std::string::npos);
  EXPECT_NE(prompt->find("<｜User｜>Hello<｜Assistant｜><think>"),
            std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ThinkingModeAddsThinkAfterLastUser) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "Hello");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = true;
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  // An absent reasoning_effort resolves to the "high" tier, so the prefix is
  // present. See ReasoningEffortHighPrefixesThinkingPrompt.
  EXPECT_EQ(*prompt,
            std::string("<｜begin▁of▁sentence｜>") +
                "Reasoning Effort: Absolute maximum with no shortcuts "
                "permitted.\n"
                "You MUST be very thorough in your thinking and "
                "comprehensively decompose the problem to resolve the root "
                "cause, rigorously stress-testing your logic against all "
                "potential paths, edge cases, and adversarial scenarios.\n"
                "Explicitly write out your entire deliberation process, "
                "documenting every intermediate step, considered alternative, "
                "and rejected hypothesis to ensure absolutely no assumption is "
                "left unchecked.\n\n"
                "<｜User｜>Hello<｜Assistant｜><think>");
}

TEST(DeepseekV4ChatTemplate, ReportsRenderedGenerationMode) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  messages.emplace_back("user", "Hello");

  auto chat = encoder.apply_with_generation_mode(
      messages,
      /*json_tools=*/{},
      nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(chat.has_value());
  EXPECT_EQ(chat->generation_mode, ChatTemplateGenerationMode::CHAT);

  auto reasoning = encoder.apply_with_generation_mode(
      messages,
      /*json_tools=*/{},
      nlohmann::ordered_json{{"thinking", true}});
  ASSERT_TRUE(reasoning.has_value());
  EXPECT_EQ(reasoning->generation_mode, ChatTemplateGenerationMode::REASONING);
}

TEST(DeepseekV4ChatTemplate, UsesToolCallsBlockName) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "weather?");
  Message assistant_msg = make_assistant_tool_call(
      "", "call_001", "get_weather", R"({"location":"Beijing"})");
  assistant_msg.reasoning_content = "Need weather data.";
  messages.push_back(assistant_msg);

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = true;
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("<｜DSML｜tool_calls>"), std::string::npos);
  EXPECT_NE(prompt->find("</｜DSML｜tool_calls>"), std::string::npos);
  EXPECT_EQ(prompt->find("<｜DSML｜function_calls>"), std::string::npos);
  EXPECT_NE(prompt->find("Need weather data.</think>"), std::string::npos);
}

TEST(DeepseekV41ChatTemplate, RendersSpacedToolInstructionsAndHistory) {
  const DeepseekV41ChatTemplate encoder;
  JsonTool tool("function",
                JsonFunction("search", "Find a,b: c", {{"type", "object"}}));
  tool.function.defer_loading = false;
  JsonTool deferred("function", JsonFunction("hidden", "", {}));
  deferred.function.defer_loading = true;
  const ChatMessages messages = {
      {"user", "Search"},
      make_assistant_tool_call(
          "",
          "id",
          "search",
          R"({"query":"杭州","flags":{"items":[true,null,1e15]}})"),
      {"tool", "Found"}};
  const auto prompt =
      encoder.apply(messages, {tool, deferred}, {{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_TRUE(
      prompt->starts_with("<｜begin▁of▁sentence｜><｜System｜>\n\n## Tools\n"));
  EXPECT_NE(prompt->find("\"<｜DSML｜ calls>\" block"), std::string::npos);
  EXPECT_NE(prompt->find("<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
                         "<｜DSML｜ parameter name=\"$PARAMETER_NAME\""),
            std::string::npos);
  EXPECT_NE(
      prompt->find(
          R"({"name": "search", "description": "Find a,b: c", "parameters": {"type": "object"}})"),
      std::string::npos);
  EXPECT_EQ(prompt->find("hidden"), std::string::npos);
  EXPECT_EQ(prompt->find("defer_loading"), std::string::npos);
  EXPECT_TRUE(prompt->ends_with(
      "<｜User｜>Search<｜Assistant｜></think>\n\n"
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n"
      "<｜DSML｜ parameter name=\"query\" string=\"true\">杭州</｜DSML｜ "
      "parameter>\n"
      "<｜DSML｜ parameter name=\"flags\" string=\"false\">"
      "{\"items\": [true, null, 1000000000000000.0]}</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
      "<｜User｜><tool_result>Found</tool_result><｜Assistant｜></think>"));
  EXPECT_FALSE(encoder.apply(messages, {deferred}, {}).has_value());
}

TEST(DeepseekV41ChatTemplate, PreservesDoubleEncodedAndNonObjectArguments) {
  const DeepseekV41ChatTemplate encoder;
  const ChatMessages messages = {
      {"user", "Write"},
      make_assistant_tool_call("", "a", "write", R"("{\"text\":\"a,b\"}")"),
      make_assistant_tool_call("", "b", "write", "[1,2]")};
  const auto prompt = encoder.apply(messages);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_TRUE(prompt->starts_with(
      "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 "));
  EXPECT_NE(
      prompt->find(
          R"(<｜DSML｜ parameter name="text" string="true">a,b</｜DSML｜ parameter>)"),
      std::string::npos);
  EXPECT_NE(
      prompt->find(
          R"(<｜DSML｜ parameter name="arguments" string="true">[1,2]</｜DSML｜ parameter>)"),
      std::string::npos);
}

TEST(DeepseekV41ChatTemplate, ValidatesNumericEffortAndKeepsSystemTurns) {
  const DeepseekV41ChatTemplate encoder;
  const ChatMessages messages = {
      {"system", "A"}, {"user", "Q"}, {"system", "B"}};
  const auto prompt = encoder.apply(messages, {}, {{"reasoning_effort", 42}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(
      *prompt,
      "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 42 "
      "(range 1-100, the higher the value, the more thorough "
      "the reasoning)\n\nA<｜User｜>Q<｜System｜>B<｜Assistant｜><think>");
  for (const int32_t invalid : {0, 101}) {
    EXPECT_FALSE(encoder.apply(messages, {}, {{"reasoning_effort", invalid}})
                     .has_value());
  }
}

TEST(DeepseekV41ChatTemplate, KeepsReasoningUntilTheNextUserTurn) {
  const DeepseekV41ChatTemplate encoder;
  ChatMessages messages = {{"user", "Q"},
                           make_assistant_tool_call("", "a", "search", "{}"),
                           {"tool", "A"}};
  messages[1].reasoning_content = "Look it up.";
  const auto prompt =
      encoder.apply(messages, {}, {{"add_generation_prompt", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("<think>Look it up.</think>\n\n<｜DSML｜ calls>"),
            std::string::npos);
  EXPECT_TRUE(prompt->ends_with("<tool_result>A</tool_result>"));

  messages.emplace_back("user", "Next");
  const auto next = encoder.apply(messages);
  ASSERT_TRUE(next.has_value());
  EXPECT_EQ(next->find("Look it up."), std::string::npos);
  EXPECT_TRUE(next->ends_with(
      "<tool_result>A</tool_result>\n\nNext<｜Assistant｜><think>"));
}

TEST(DeepseekV41ChatTemplate, ContinuesOrClosesFinalToolCall) {
  const DeepseekV41ChatTemplate encoder;
  const ChatMessages messages = {
      {"user", "Q"}, make_assistant_tool_call("", "a", "search", "{}")};
  const auto prompt = encoder.apply(messages);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_TRUE(
      prompt->ends_with("</｜DSML｜ calls><｜end▁of▁sentence｜>"
                        "<｜Assistant｜><think>"));
  const auto continued =
      encoder.apply(messages, {}, {{"continue_final_message", true}});
  ASSERT_TRUE(continued.has_value());
  EXPECT_TRUE(continued->ends_with("</｜DSML｜ calls>"));
}

TEST(DeepseekV4ChatTemplate, ToolResultIsMergedAsUserToolResult) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "weather?");
  messages.push_back(make_assistant_tool_call(
      "", "call_001", "get_weather", R"({"location":"Beijing"})"));

  Message tool_msg("tool", R"({"temperature":22})");
  tool_msg.tool_call_id = "call_001";
  messages.push_back(tool_msg);

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = false;
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("<｜User｜><tool_result>{\"temperature\":22}"
                         "</tool_result><｜Assistant｜></think>"),
            std::string::npos);
  EXPECT_EQ(prompt->find("<function_results>"), std::string::npos);
  EXPECT_EQ(prompt->find("<result>"), std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ToolsInjectionUsesV4SchemaText) {
  const DeepseekV4ChatTemplate encoder;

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

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  auto prompt = encoder.apply(messages, tools, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("You can invoke tools by writing a "
                         "\"<｜DSML｜tool_calls>\" block"),
            std::string::npos);
  EXPECT_NE(prompt->find("### Available Tool Schemas"), std::string::npos);
  EXPECT_NE(prompt->find("get_weather"), std::string::npos);
  EXPECT_EQ(prompt->find("<functions>"), std::string::npos);
}

TEST(DeepseekV4ChatTemplate, AttachesToolsToFirstSystemMessage) {
  const DeepseekV4ChatTemplate encoder;
  const ChatMessages messages = {{"system", "first instruction"},
                                 {"system", "second instruction"},
                                 {"user", "hello"}};
  const std::vector<JsonTool> tools = {
      {"function", {"lookup", "search", {{"type", "object"}}}}};
  const auto prompt = encoder.apply(messages, tools, {{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_TRUE(prompt->starts_with(
      "<｜begin▁of▁sentence｜>first instruction\n\n## Tools"));
  const size_t schema = prompt->find("lookup");
  ASSERT_NE(schema, std::string::npos);
  EXPECT_NE(prompt->find("second instruction<｜User｜>hello", schema),
            std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ToolsKeepHistoricalReasoning) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "hello");
  Message old_assistant("assistant", "hi");
  old_assistant.reasoning_content = "historical reasoning";
  messages.push_back(old_assistant);
  messages.emplace_back("user", "weather?");

  std::vector<JsonTool> tools;
  JsonTool tool;
  tool.type = "function";
  tool.function.name = "get_weather";
  tool.function.parameters = nlohmann::json{{"type", "object"}};
  tools.push_back(tool);

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = true;
  kwargs["drop_thinking"] = true;
  auto prompt = encoder.apply(messages, tools, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("historical reasoning</think>"), std::string::npos);
}

TEST(DeepseekV4ChatTemplate, LatestReminderUsesDedicatedToken) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("system", "该助手为DeepSeek。");
  messages.emplace_back("latest_reminder", "2026-02-21,星期六,广州,App,中文");
  messages.emplace_back("user", "你好");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = false;
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜>该助手为DeepSeek。"
            "<｜latest_reminder｜>2026-02-21,星期六,广州,App,中文"
            "<｜User｜>你好<｜Assistant｜></think>");
}

TEST(DeepseekV4ChatTemplate, AdjacentUserMessagesAreMergedAsContentBlocks) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "first");
  messages.emplace_back("user", "second");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = false;
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜><｜User｜>first\n\nsecond"
            "<｜Assistant｜></think>");
}

TEST(DeepseekV4ChatTemplate, PreservesSeparatorsAroundEmptyTextAndToolResults) {
  const DeepseekV4ChatTemplate encoder;
  const std::string tool_content =
      std::string("工具结果🙂") + '\0' +
      "{content}{thinking_content}{reasoning}{tool_calls}{dsml_token}";
  ChatMessages messages;
  messages.reserve(6);
  messages.emplace_back("user", "run tools");
  messages.emplace_back(make_multi_tool_call());
  messages.emplace_back("user", "");
  Message first_result("tool", "");
  first_result.tool_call_id = "call_first";
  messages.emplace_back(std::move(first_result));
  Message second_result("tool", tool_content);
  second_result.tool_call_id = "call_second";
  messages.emplace_back(std::move(second_result));
  messages.emplace_back("user", "");

  const auto prompt = encoder.apply(
      messages, /*json_tools=*/{}, nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  const std::string expected =
      std::string(
          "<｜begin▁of▁sentence｜><｜User｜>run tools"
          "<｜Assistant｜></think>\n\n<｜DSML｜tool_calls>"
          "\n<｜DSML｜invoke name=\"first_tool\">"
          "\n<｜DSML｜parameter name=\"value\" string=\"false\">1"
          "</｜DSML｜parameter>\n</｜DSML｜invoke>"
          "\n<｜DSML｜invoke name=\"second_tool\">"
          "\n<｜DSML｜parameter name=\"value\" string=\"false\">2"
          "</｜DSML｜parameter>\n</｜DSML｜invoke>"
          "\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>"
          "<｜User｜>\n\n<tool_result></tool_result>"
          "\n\n<tool_result>") +
      tool_content + "</tool_result>\n\n<｜Assistant｜></think>";
  EXPECT_EQ(*prompt, expected);
}

TEST(DeepseekV4ChatTemplate, ToolResultsAreSortedByToolCallId) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "run tools");
  messages.push_back(make_multi_tool_call());

  Message second_result("tool", "second result");
  second_result.tool_call_id = "call_second";
  messages.push_back(second_result);

  Message first_result("tool", "first result");
  first_result.tool_call_id = "call_first";
  messages.push_back(first_result);

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  size_t first_pos = prompt->find("<tool_result>first result</tool_result>");
  size_t second_pos = prompt->find("<tool_result>second result</tool_result>");
  ASSERT_NE(first_pos, std::string::npos);
  ASSERT_NE(second_pos, std::string::npos);
  EXPECT_LT(first_pos, second_pos);
}

TEST(DeepseekV4ChatTemplate, OrderedToolResultsKeepTheirOrder) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  messages.emplace_back("user", "run tools");
  messages.emplace_back(make_multi_tool_call());
  Message first_result("tool", "first result");
  first_result.tool_call_id = "call_first";
  messages.emplace_back(std::move(first_result));
  Message second_result("tool", "second result");
  second_result.tool_call_id = "call_second";
  messages.emplace_back(std::move(second_result));

  const auto prompt = encoder.apply(
      messages, /*json_tools=*/{}, nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("<｜User｜><tool_result>first result</tool_result>"
                         "\n\n<tool_result>second result</tool_result>"
                         "<｜Assistant｜></think>"),
            std::string::npos);
}

TEST(DeepseekV4ChatTemplate, SortingToolResultsPreservesTextBlockPositions) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  messages.emplace_back("user", "run tools");
  messages.emplace_back(make_multi_tool_call());
  Message second_result("tool", "second result");
  second_result.tool_call_id = "call_second";
  messages.emplace_back(std::move(second_result));
  messages.emplace_back("user", "between results");
  Message first_result("tool", "first result");
  first_result.tool_call_id = "call_first";
  messages.emplace_back(std::move(first_result));

  const auto prompt = encoder.apply(
      messages, /*json_tools=*/{}, nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("<｜User｜><tool_result>first result</tool_result>"
                         "\n\nbetween results\n\n"
                         "<tool_result>second result</tool_result>"
                         "<｜Assistant｜></think>"),
            std::string::npos);
}

TEST(DeepseekV4ChatTemplate, UnknownToolResultsPrecedeLastDuplicateCallId) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  messages.emplace_back("user", "run tools");
  Message assistant = make_multi_tool_call();
  assistant.tool_calls->emplace_back(assistant.tool_calls->front());
  messages.emplace_back(std::move(assistant));
  Message first_result("tool", "duplicate result");
  first_result.tool_call_id = "call_first";
  messages.emplace_back(std::move(first_result));
  Message second_result("tool", "second result");
  second_result.tool_call_id = "call_second";
  messages.emplace_back(std::move(second_result));
  Message unknown_result("tool", "unknown result");
  unknown_result.tool_call_id = "unknown";
  messages.emplace_back(std::move(unknown_result));

  const auto prompt = encoder.apply(
      messages, /*json_tools=*/{}, nlohmann::ordered_json{{"thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("<｜User｜><tool_result>unknown result</tool_result>"
                         "\n\n<tool_result>second result</tool_result>"
                         "\n\n<tool_result>duplicate result</tool_result>"
                         "<｜Assistant｜></think>"),
            std::string::npos);
}

TEST(DeepseekV4ChatTemplate, ThinkingHistoryDropsReasoningBeforeLastUser) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages;
  messages.emplace_back("user", "first question");
  Message assistant("assistant", "first answer");
  assistant.reasoning_content = "old reasoning";
  messages.emplace_back(std::move(assistant));
  messages.emplace_back("user", "second question");

  const nlohmann::ordered_json kwargs = {{"thinking", true},
                                         {"reasoning_effort", "low"}};
  const auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜><｜User｜>first question"
            "<｜Assistant｜></think>first answer<｜end▁of▁sentence｜>"
            "<｜User｜>second question<｜Assistant｜><think>");
}

TEST(DeepseekV4ChatTemplate, KeepsReasoningAcrossToolResultsWhenRequested) {
  const DeepseekV4ChatTemplate encoder;
  ChatMessages messages = {{"user", "check"},
                           make_assistant_tool_call("", "a", "lookup", "{}"),
                           {"tool", "found"},
                           {"assistant", "done"},
                           {"user", "continue"}};
  messages[1].reasoning_content = "search first";
  messages[2].tool_call_id = "a";
  messages[3].reasoning_content = "check result";
  const auto prompt = encoder.apply(
      messages, {}, {{"thinking", true}, {"drop_thinking", false}});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find("<｜Assistant｜><think>search first</think>\n\n"
                         "<｜DSML｜tool_calls>"),
            std::string::npos);
  EXPECT_NE(prompt->find("<tool_result>found</tool_result>"
                         "<｜Assistant｜><think>check result</think>done"),
            std::string::npos);
}

std::optional<std::string> render_with_effort(const std::string& effort) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "hard problem");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = true;
  if (!effort.empty()) {
    kwargs["reasoning_effort"] = effort;
  }
  return encoder.apply(messages, /*json_tools=*/{}, kwargs);
}

// DeepSeek-V4-Flash-0731 introduced a third tier above "high". Only "max"
// reaches it.
TEST(DeepseekV4ChatTemplate, ReasoningEffortMaxPrefixesThinkingPrompt) {
  auto prompt = render_with_effort("max");
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("Reasoning Effort: Beyond maximum"),
            std::string::npos);
  EXPECT_EQ(prompt->find("Reasoning Effort: Absolute maximum"),
            std::string::npos);
  EXPECT_LT(prompt->find("Reasoning Effort: Beyond maximum"),
            prompt->find("<｜User｜>hard problem"));
}

// "high" and its alias "xhigh" carry the "Absolute maximum" prefix, as does an
// absent or unrecognized value.
TEST(DeepseekV4ChatTemplate, ReasoningEffortHighPrefixesThinkingPrompt) {
  for (const std::string effort : {"high", "xhigh", "unexpected", ""}) {
    auto prompt = render_with_effort(effort);
    ASSERT_TRUE(prompt.has_value()) << "effort=" << effort;
    EXPECT_NE(prompt->find("Reasoning Effort: Absolute maximum"),
              std::string::npos)
        << "effort=" << effort;
    EXPECT_EQ(prompt->find("Reasoning Effort: Beyond maximum"),
              std::string::npos)
        << "effort=" << effort;
    EXPECT_LT(prompt->find("Reasoning Effort: Absolute maximum"),
              prompt->find("<｜User｜>hard problem"))
        << "effort=" << effort;
  }
}

// "minimal", "low" and "medium" collapse to the "low" tier, which renders no
// prefix at all.
TEST(DeepseekV4ChatTemplate, ReasoningEffortLowAddsNoPrefix) {
  for (const std::string effort : {"minimal", "low", "medium"}) {
    auto prompt = render_with_effort(effort);
    ASSERT_TRUE(prompt.has_value()) << "effort=" << effort;
    EXPECT_EQ(prompt->find("Reasoning Effort:"), std::string::npos)
        << "effort=" << effort;
    EXPECT_NE(prompt->find("<｜User｜>hard problem"), std::string::npos)
        << "effort=" << effort;
  }
}

// "none" disables thinking outright even though thinking=true was passed, so
// the prompt is rendered in chat mode (closing </think> instead of <think>).
TEST(DeepseekV4ChatTemplate, ReasoningEffortNoneDisablesThinking) {
  auto prompt = render_with_effort("none");
  ASSERT_TRUE(prompt.has_value());

  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜><｜User｜>hard problem"
            "<｜Assistant｜></think>");
}

// A reasoning_effort on its own enables thinking, without any thinking flag.
TEST(DeepseekV4ChatTemplate, ReasoningEffortAloneEnablesThinking) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "hard problem");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["reasoning_effort"] = "max";
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_NE(prompt->find("Reasoning Effort: Beyond maximum"),
            std::string::npos);
  EXPECT_NE(prompt->find("<｜Assistant｜><think>"), std::string::npos);
}

// An explicit thinking flag still wins over the effort, and chat mode never
// carries a prefix.
TEST(DeepseekV4ChatTemplate, ExplicitThinkingFalseOverridesReasoningEffort) {
  const DeepseekV4ChatTemplate encoder;

  ChatMessages messages;
  messages.emplace_back("user", "hard problem");

  nlohmann::ordered_json kwargs = nlohmann::json::object();
  kwargs["thinking"] = false;
  kwargs["reasoning_effort"] = "max";
  auto prompt = encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());

  EXPECT_EQ(*prompt,
            "<｜begin▁of▁sentence｜><｜User｜>hard problem"
            "<｜Assistant｜></think>");
}

}  // namespace
}  // namespace xllm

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

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "function_call_parser.h"

namespace xllm {
namespace function_call {

class Glm47DetectorTest : public ::testing::Test {
 protected:
  Glm47Detector detector_;
  const std::vector<JsonTool> tools_ = {
      {"function",
       {"get_weather",
        "",
        {{"properties",
          {{"city", {{"type", "string"}}}, {"date", {{"type", "string"}}}}}}}},
      {"function",
       {"calculate",
        "",
        {{"properties",
          {{"expression", {{"type", "string"}}},
           {"precision", {{"type", "number"}}}}}}}}};
};

// Test single tool call parsing (GLM-4.7 compact format)
TEST_F(Glm47DetectorTest, SingleToolCallParsing) {
  std::string text =
      "Please help me check the weather "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>北京</arg_value>"
      "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Please help me check the weather");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);  // Base class always returns -1
  EXPECT_EQ(call.name, "get_weather");

  // Verify parameter JSON
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "北京");
  EXPECT_EQ(params["date"], "2024-06-27");
}

// Test multiple tool calls parsing (GLM-4.7 format)
TEST_F(Glm47DetectorTest, MultipleToolCallsParsing) {
  std::string text =
      "Please help me check the weather and calculate "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>上海</arg_value>"
      "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>"
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>北京</arg_value>"
      "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text,
            "Please help me check the weather and calculate");
  ASSERT_EQ(result.calls.size(), 2);

  // Verify first tool call
  const auto& call1 = result.calls[0];
  EXPECT_EQ(call1.tool_index, -1);
  EXPECT_TRUE(call1.name.has_value());
  EXPECT_EQ(call1.name.value(), "get_weather");

  nlohmann::json params1 = nlohmann::json::parse(call1.parameters);
  EXPECT_EQ(params1["city"], "上海");
  EXPECT_EQ(params1["date"], "2024-06-27");

  // Verify second tool call
  const auto& call2 = result.calls[1];
  EXPECT_EQ(call2.tool_index, -1);
  EXPECT_TRUE(call2.name.has_value());
  EXPECT_EQ(call2.name.value(), "get_weather");

  nlohmann::json params2 = nlohmann::json::parse(call2.parameters);
  EXPECT_EQ(params2["city"], "北京");
  EXPECT_EQ(params2["date"], "2024-06-27");
}

// Test GLM-4.7 specific compact format
TEST_F(Glm47DetectorTest, Glm47CompactFormat) {
  std::string text =
      "Weather query "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value></tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Weather query");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name, "get_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "Beijing");
}

TEST_F(Glm47DetectorTest, Glm52AutoParserUsesGlm5Format) {
  EXPECT_EQ(FunctionCallParser::get_parser_auto("auto", "glm_moe_dsa"), "glm5");
  EXPECT_EQ(FunctionCallParser::get_parser_auto("auto", "glm_moe_dsa_mtp"),
            "glm5");
}

TEST_F(Glm47DetectorTest, Glm52CompactXmlToolCallParsing) {
  std::string text =
      "Need current weather "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value>"
      "<arg_key>date</arg_key><arg_value>2026-06-26</arg_value></tool_call>";

  FunctionCallParser parser(tools_, "glm5");
  auto [normal_text, calls] = parser.parse_non_stream(text);

  EXPECT_EQ(normal_text, "Need current weather");
  ASSERT_EQ(calls.size(), 1);

  const ToolCallItem& call = calls[0];
  EXPECT_EQ(call.name, "get_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "Beijing");
  EXPECT_EQ(params["date"], "2026-06-26");
}

TEST_F(Glm47DetectorTest, KeepsNormalTextBetweenAndAfterToolCalls) {
  std::string text =
      "First "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value></tool_call>"
      " middle "
      "<tool_call>calculate<arg_key>expression</arg_key><arg_value>1 + 2</"
      "arg_value></tool_call>"
      " done";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "First  middle  done");
  ASSERT_EQ(result.calls.size(), 2);
  EXPECT_EQ(result.calls[0].name.value(), "get_weather");
  EXPECT_EQ(result.calls[1].name.value(), "calculate");
}

TEST_F(Glm47DetectorTest, DropsTrailingIncompleteToolCallFromNormalText) {
  std::string text =
      "First "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value></tool_call>"
      " after "
      "<tool_call>calculate<arg_key>expression</arg_key><arg_value>1 +";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "First  after");
  ASSERT_EQ(result.calls.size(), 1);
  EXPECT_EQ(result.calls[0].name.value(), "get_weather");
}

// Test number type coercion
TEST_F(Glm47DetectorTest, NumberTypeCoercion) {
  std::string text =
      "Calculate with precision "
      "<tool_call>calculate<arg_key>expression</arg_key><arg_value>3.14 * "
      "2</arg_value>"
      "<arg_key>precision</arg_key><arg_value>2</arg_value></tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Calculate with precision");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name.value(), "calculate");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["expression"], "3.14 * 2");
  // precision should be parsed as number
  EXPECT_TRUE(params["precision"].is_number());
  EXPECT_EQ(params["precision"], 2);
}

// Test empty tool call content
TEST_F(Glm47DetectorTest, EmptyToolCallContent) {
  std::string text = "Test empty content <tool_call>test</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Test empty content");
  EXPECT_EQ(result.calls.size(), 0);  // Empty content should be ignored
}

// Test incomplete tool call
TEST_F(Glm47DetectorTest, IncompleteToolCall) {
  std::string text =
      "Incomplete tool call "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Incomplete tool call");
  EXPECT_EQ(result.calls.size(), 0);  // Incomplete calls should be ignored
}

// Test unknown tool name handling
TEST_F(Glm47DetectorTest, UnknownToolName) {
  std::string text =
      "Unknown tool "
      "<tool_call>unknown_tool<arg_key>param</arg_key><arg_value>value</"
      "arg_value></tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Unknown tool");
  // Base class will skip unknown tools
  EXPECT_EQ(result.calls.size(), 0);
}

// Test complex nested JSON parameters
TEST_F(Glm47DetectorTest, ComplexNestedJsonParameters) {
  std::string text =
      "Complex parameter test "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value>"
      "<arg_key>options</arg_key><arg_value>{\"include_forecast\": true, "
      "\"days\": 7}</arg_value>"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Complex parameter test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "Beijing");
  EXPECT_TRUE(params["options"]["include_forecast"]);
  EXPECT_EQ(params["options"]["days"], 7);
}

// Test special characters handling
TEST_F(Glm47DetectorTest, SpecialCharactersHandling) {
  std::string text =
      "Special characters test "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>New York "
      "City</arg_value>"
      "<arg_key>note</arg_key><arg_value>Contains "
      "symbols！@#$%^&*()_+=</arg_value>"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Special characters test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "New York City");
  EXPECT_EQ(params["note"], "Contains symbols！@#$%^&*()_+=");
}

// Test whitespace handling in arg values
TEST_F(Glm47DetectorTest, WhitespaceHandlingInArgValues) {
  std::string text =
      "Whitespace test "
      "<tool_call>get_weather<arg_key>  city  </arg_key><arg_value>  Beijing  "
      "</arg_value>"
      "<arg_key>\t\ndate\r\n</arg_key><arg_value>\n\t2024-06-27\r\n</arg_value>"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Whitespace test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "Beijing");  // Whitespace should be trimmed
  EXPECT_EQ(params["date"], "2024-06-27");
}

TEST_F(Glm47DetectorTest, StreamingParseWithNormalText) {
  auto prefix = detector_.parse_streaming_increment(
      /*new_text=*/"Weather <tool_call>get_weather", tools_);
  EXPECT_TRUE(prefix.calls.empty());
  auto name = detector_.parse_streaming_increment(
      /*new_text=*/"<arg_key>city</arg_key><arg_value>", tools_);
  EXPECT_EQ(prefix.normal_text + name.normal_text, "Weather ");
  ASSERT_EQ(name.calls.size(), 1);
  EXPECT_EQ(name.calls[0].name, "get_weather");
  auto args = detector_.parse_streaming_increment(
      /*new_text=*/"Beijing</arg_value></tool_call>", tools_);
  ASSERT_EQ(args.calls.size(), 1);
  EXPECT_EQ(nlohmann::json::parse(args.calls[0].parameters).at(/*key=*/"city"),
            "Beijing");
}

// Object/array arg values also end with '}'. Streaming must still emit the
// root-object closing brace; otherwise clients see truncated JSON like
// {"city":"Beijing","config":"{\"nested\": {\"deep\": \"value\"}}"
// (missing the final root '}').
TEST_F(Glm47DetectorTest, StreamingParseClosesRootAfterObjectArgValue) {
  // Keep name and args in separate increments: name is emitted on the first
  // <arg_key>, and argument JSON increments are only produced afterwards.
  std::string chunk1 = "<tool_call>get_weather";
  std::string chunk2 =
      "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
      "<arg_key>config</arg_key><arg_value>{\"nested\": {\"deep\": "
      "\"value\"}}</arg_value>";
  std::string chunk3 = "</tool_call>";

  auto result1 = detector_.parse_streaming_increment(chunk1, tools_);
  EXPECT_EQ(result1.calls.size(), 0);

  auto result2 = detector_.parse_streaming_increment(chunk2, tools_);
  ASSERT_GE(result2.calls.size(), 1);
  EXPECT_TRUE(result2.calls[0].name.has_value());
  EXPECT_EQ(result2.calls[0].name.value(), "get_weather");

  auto result3 = detector_.parse_streaming_increment(chunk3, tools_);

  std::string streamed_args;
  for (const auto& call : result2.calls) {
    if (!call.name.has_value()) {
      streamed_args += call.parameters;
    }
  }
  for (const auto& call : result3.calls) {
    if (!call.name.has_value()) {
      streamed_args += call.parameters;
    }
  }

  ASSERT_FALSE(streamed_args.empty());
  EXPECT_EQ(streamed_args.back(), '}');
  // Without the root closer, this parse fails. Streaming may emit object/array
  // arg values as escaped JSON strings; only require a complete root object.
  nlohmann::json params = nlohmann::json::parse(streamed_args);
  ASSERT_TRUE(params.is_object());
  EXPECT_EQ(params["city"], "Beijing");
  ASSERT_TRUE(params.contains("config"));
}

// Test invalid JSON in arg values
TEST_F(Glm47DetectorTest, InvalidJsonInArgValues) {
  std::string text =
      "Invalid JSON test "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value>"
      "<arg_key>config</arg_key><arg_value>{invalid json}</arg_value>"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Invalid JSON test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "Beijing");
  EXPECT_EQ(params["config"], "{invalid json}");  // Should be treated as string
}

// Test nested braces in JSON values
TEST_F(Glm47DetectorTest, NestedBracesInJsonValues) {
  std::string text =
      "Nested braces test "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</"
      "arg_value>"
      "<arg_key>config</arg_key><arg_value>{\"nested\": {\"deep\": "
      "\"value\"}}</arg_value>"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Nested braces test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);
  EXPECT_EQ(call.name.value(), "get_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "Beijing");
  EXPECT_EQ(params["config"]["nested"]["deep"], "value");
}

// Regression test for issue #751: std::regex stack overflow on large payloads
// The old regex implementation with [\s\S]*? pattern caused O(n) recursion
// depth, leading to stack overflow on inputs larger than ~46KB (depending on
// stack size). The fix uses string::find() and substr() for O(1) stack usage.
TEST_F(Glm47DetectorTest, LargePayloadNoStackOverflow) {
  // Create a tool that accepts large content
  nlohmann::json write_params = {
      {"type", "object"},
      {"properties",
       {{"filename", {{"type", "string"}, {"description", "Filename"}}},
        {"content",
         {{"type", "string"}, {"description", "Content to write"}}}}},
      {"required", {"filename", "content"}}};

  JsonFunction write_func("write_file", "Write content to file", write_params);
  JsonTool write_tool("function", write_func);
  std::vector<JsonTool> tools = {write_tool};

  // Test with 50KB payload (larger than the ~46KB that caused stack overflow)
  std::string large_content(50000, 'A');
  std::string text =
      "Test "
      "<tool_call>write_file"
      "<arg_key>filename</arg_key><arg_value>test.txt</arg_value>"
      "<arg_key>content</arg_key><arg_value>" +
      large_content +
      "</arg_value>"
      "</tool_call>";

  // This would crash with stack overflow before the fix
  auto result = detector_.detect_and_parse(text, tools);

  EXPECT_EQ(result.normal_text, "Test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name.value(), "write_file");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["filename"], "test.txt");
  EXPECT_EQ(params["content"].get<std::string>().size(), 50000);
}

// Test with Chinese content to validate UTF-8 handling with large payloads
TEST_F(Glm47DetectorTest, LargeChinesePayloadNoStackOverflow) {
  nlohmann::json write_params = {
      {"type", "object"},
      {"properties",
       {{"filename", {{"type", "string"}}}, {"content", {{"type", "string"}}}}},
      {"required", {"filename", "content"}}};

  JsonFunction write_func("write_file", "Write content to file", write_params);
  JsonTool write_tool("function", write_func);
  std::vector<JsonTool> tools = {write_tool};

  // Generate ~50KB of Chinese content (each char is 3 bytes in UTF-8)
  std::string chinese_char = "测";  // 3 bytes in UTF-8
  std::string large_content;
  large_content.reserve(50000);
  for (int i = 0; i < 16667; ++i) {  // 16667 * 3 ≈ 50KB
    large_content += chinese_char;
  }

  std::string text =
      "<tool_call>write_file"
      "<arg_key>filename</arg_key><arg_value>中文.txt</arg_value>"
      "<arg_key>content</arg_key><arg_value>" +
      large_content +
      "</arg_value>"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools);

  ASSERT_EQ(result.calls.size(), 1);
  const auto& call = result.calls[0];
  EXPECT_EQ(call.name.value(), "write_file");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["filename"], "中文.txt");
  // Verify content length (each Chinese char is 3 bytes)
  EXPECT_GE(params["content"].get<std::string>().size(), 49000);
}

// Test streaming with large payload
TEST_F(Glm47DetectorTest, StreamingLargePayloadNoStackOverflow) {
  const std::vector<JsonTool> tools = {
      {"function",
       {"write_file",
        "",
        {{"properties", {{"content", {{"type", "string"}}}}}}}}};
  const std::string large_content(20000, 'X');
  const std::string full_text =
      "<tool_call>write_file<arg_key>content</arg_key><arg_value>" +
      large_content + "</arg_value></tool_call>";

  bool found_name = false;
  bool found_args = false;
  constexpr size_t kChunkSize = 1000;
  for (size_t i = 0; i < full_text.size(); i += kChunkSize) {
    auto result = detector_.parse_streaming_increment(
        full_text.substr(i, kChunkSize), tools);
    for (const auto& call : result.calls) {
      found_name |= call.name == "write_file";
      found_args |= !call.parameters.empty();
    }
  }
  EXPECT_TRUE(found_name);
  EXPECT_TRUE(found_args);
}

TEST_F(Glm47DetectorTest, StreamingUtf8ByteByByte) {
  const std::string city = "Aé北京😊\"\\";
  const std::string text =
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>" + city +
      "</arg_value></tool_call>";
  std::string arguments;
  for (char ch : text) {
    auto result = detector_.parse_streaming_increment(
        std::string(/*count=*/1, ch), tools_);
    for (const auto& call : result.calls) {
      arguments += call.parameters;
    }
  }
  EXPECT_EQ(nlohmann::json::parse(arguments).at(/*key=*/"city"), city);
}

// Test UTF-8 in non-streaming (full parse) mode still works
TEST_F(Glm47DetectorTest, NonStreamingParseWithUtf8) {
  std::string text =
      "Query for city "
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>北京</arg_value>"
      "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Query for city");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name, "get_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["city"], "北京");
  EXPECT_EQ(params["date"], "2024-06-27");
}

}  // namespace function_call
}  // namespace xllm

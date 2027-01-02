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

#include "glm45_detector.h"

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace xllm {
namespace function_call {

class Glm45DetectorTest : public ::testing::Test {
 protected:
  Glm45Detector detector_;
  const std::vector<JsonTool> tools_ = {
      {"function", {"get_current_weather", "", {}}},
      {"function", {"calculate", "", {}}}};
};

TEST_F(Glm45DetectorTest, SingleToolCallParsing) {
  std::string text =
      "Please help me check the weather <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Beijing</arg_value>\n"
      "<arg_key>unit</arg_key>\n<arg_value>celsius</arg_value>\n</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Please help me check the weather");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name, "get_current_weather");

  // Verify parameter JSON
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_EQ(params["unit"], "celsius");
}

// Test multiple tool calls parsing
TEST_F(Glm45DetectorTest, MultipleToolCallsParsing) {
  std::string text =
      "Please help me check the weather and calculate an expression "
      "<tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Shanghai</arg_value>\n</"
      "tool_call>"
      "<tool_call>calculate\n"
      "<arg_key>expression</arg_key>\n<arg_value>2 + 3 * "
      "4</arg_value>\n</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text,
            "Please help me check the weather and calculate an expression");
  ASSERT_EQ(result.calls.size(), 2);

  // Verify first tool call
  const auto& call1 = result.calls[0];
  EXPECT_EQ(call1.name, "get_current_weather");

  nlohmann::json params1 = nlohmann::json::parse(call1.parameters);
  EXPECT_EQ(params1["location"], "Shanghai");

  // Verify second tool call
  const auto& call2 = result.calls[1];
  EXPECT_EQ(call2.name, "calculate");

  nlohmann::json params2 = nlohmann::json::parse(call2.parameters);
  EXPECT_EQ(params2["expression"], "2 + 3 * 4");
}

// Test GLM-4.5 specific format with Chinese characters
TEST_F(Glm45DetectorTest, Glm45SpecificFormatWithChinese) {
  std::string text =
      "I need weather info "
      "<tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>北京</arg_value>\n"
      "<arg_key>unit</arg_key>\n<arg_value>celsius</arg_value>\n</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "I need weather info");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name, "get_current_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "北京");
  EXPECT_EQ(params["unit"], "celsius");
}

// Test incomplete tool call (only start tag)
TEST_F(Glm45DetectorTest, IncompleteToolCall) {
  std::string text =
      "Incomplete tool call <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Beijing</arg_value>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Incomplete tool call");
  EXPECT_EQ(result.calls.size(), 0);  // Incomplete calls should be ignored
}

// Test unknown tool name handling
TEST_F(Glm45DetectorTest, UnknownToolName) {
  std::string text =
      "Unknown tool <tool_call>unknown_tool\n"
      "<arg_key>param</arg_key>\n<arg_value>value</arg_value>\n</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Unknown tool");
  // Base class will skip unknown tools, so should be 0 calls
  EXPECT_EQ(result.calls.size(), 0);
}

// Test complex nested parameters (JSON values)
TEST_F(Glm45DetectorTest, ComplexNestedJsonParameters) {
  std::string text =
      "Complex parameter test <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Beijing</arg_value>\n"
      "<arg_key>options</arg_key>\n<arg_value>{\"include_forecast\": true, "
      "\"days\": 7}</arg_value>\n"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Complex parameter test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_TRUE(params["options"]["include_forecast"]);
  EXPECT_EQ(params["options"]["days"], 7);
}

// Test special characters handling
TEST_F(Glm45DetectorTest, SpecialCharactersHandling) {
  std::string text =
      "Special characters test <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>New York City</arg_value>\n"
      "<arg_key>note</arg_key>\n<arg_value>Contains "
      "symbols！@#$%^&*()_+=</arg_value>\n"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Special characters test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "New York City");
  EXPECT_EQ(params["note"], "Contains symbols！@#$%^&*()_+=");
}

// Test tool call in the middle of text
TEST_F(Glm45DetectorTest, ToolCallInMiddleOfText) {
  std::string text =
      "Previous text <tool_call>calculate\n"
      "<arg_key>expression</arg_key>\n<arg_value>1+1</arg_value>\n"
      "</tool_call> Following text";

  auto result = detector_.detect_and_parse(text, tools_);

  // Note: According to GLM-4.5 implementation, only text before tool call is
  // preserved as normal_text
  EXPECT_EQ(result.normal_text, "Previous text");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name.value(), "calculate");
}

// Test malformed arg tags handling
TEST_F(Glm45DetectorTest, MalformedArgTagsHandling) {
  std::string text =
      "Malformed args test <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key><arg_value>Beijing</arg_value>\n"  // Missing
                                                                     // newline
      "<arg_key>unit<arg_value>celsius</arg_value>\n"  // Missing closing tag
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Malformed args test");
  // Should still parse what it can
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name.value(), "get_current_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  // The malformed unit parameter should not be parsed
  EXPECT_FALSE(params.contains("unit"));
}

// Test whitespace handling in arg values
TEST_F(Glm45DetectorTest, WhitespaceHandlingInArgValues) {
  std::string text =
      "Whitespace test <tool_call>get_current_weather\n"
      "<arg_key>  location  </arg_key>\n<arg_value>  Beijing  </arg_value>\n"
      "<arg_key>\t\nunit\r\n</arg_key>\n<arg_value>\n\tcelsius\r\n</"
      "arg_value>\n"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Whitespace test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");  // Whitespace should be trimmed
  EXPECT_EQ(params["unit"], "celsius");
}

// Test multiple sections (edge case)
TEST_F(Glm45DetectorTest, MultipleSections) {
  std::string text =
      "First section <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Beijing</arg_value>\n"
      "</tool_call> Middle text <tool_call>calculate\n"
      "<arg_key>expression</arg_key>\n<arg_value>1+1</arg_value>\n"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  // Should extract text before first tool call
  EXPECT_EQ(result.normal_text, "First section");
  // Should parse all tool calls
  ASSERT_EQ(result.calls.size(), 2);

  EXPECT_EQ(result.calls[0].name.value(), "get_current_weather");
  EXPECT_EQ(result.calls[1].name.value(), "calculate");
}

// Test edge case: nested braces in JSON values
TEST_F(Glm45DetectorTest, NestedBracesInJsonValues) {
  std::string text =
      "Nested braces test <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Beijing</arg_value>\n"
      "<arg_key>config</arg_key>\n<arg_value>{\"nested\": {\"deep\": "
      "\"value\"}}</arg_value>\n"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Nested braces test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.name.value(), "get_current_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_EQ(params["config"]["nested"]["deep"], "value");
}

TEST_F(Glm45DetectorTest, StreamingParseWithNormalText) {
  auto result = detector_.parse_streaming_increment(
      /*new_text=*/"Please check <tool_", tools_);
  EXPECT_EQ(result.normal_text, "Please check ");
  result = detector_.parse_streaming_increment(
      /*new_text=*/"call>get_current_weather\n", tools_);
  EXPECT_TRUE(result.normal_text.empty());
  EXPECT_TRUE(result.calls.empty());
  result = detector_.parse_streaming_increment(
      /*new_text=*/
      "<arg_key>location</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>"
      "<tool_call>calculate\n</tool_call>",
      tools_);
  ASSERT_EQ(result.calls.size(), 2);
  EXPECT_EQ(result.calls[0].name, "get_current_weather");
  EXPECT_EQ(result.calls[1].name, "calculate");
  EXPECT_EQ(result.calls[1].tool_index, 1);
}

// Test invalid JSON in arg values
TEST_F(Glm45DetectorTest, InvalidJsonInArgValues) {
  std::string text =
      "Invalid JSON test <tool_call>get_current_weather\n"
      "<arg_key>location</arg_key>\n<arg_value>Beijing</arg_value>\n"
      "<arg_key>config</arg_key>\n<arg_value>{invalid json}</arg_value>\n"
      "</tool_call>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Invalid JSON test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_EQ(params["config"], "{invalid json}");  // Should be treated as string
}

}  // namespace function_call
}  // namespace xllm

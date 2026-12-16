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

#include "deepseekv3_detector.h"

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace xllm {
namespace function_call {

class DeepSeekV3DetectorTest : public ::testing::Test {
 protected:
  DeepSeekV3Detector detector_;
  const std::vector<JsonTool> tools_ = {
      {"function", {"get_current_weather", "", {}}},
      {"function", {"calculate", "", {}}}};
};

TEST_F(DeepSeekV3DetectorTest, SingleToolCallParsing) {
  std::string text =
      "Please help me check the weather "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": \"Beijing\", \"unit\": "
      "\"celsius\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Please help me check the weather");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);
  EXPECT_TRUE(call.name.has_value());
  EXPECT_EQ(call.name.value(), "get_current_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_EQ(params["unit"], "celsius");
}

TEST_F(DeepSeekV3DetectorTest, MultipleToolCallsParsing) {
  std::string text =
      "Please help me check the weather and calculate an expression "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": "
      "\"Shanghai\"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<"
      "｜tool▁sep｜>calculate\n```json\n{\"expression\": \"2 + 3 * "
      "4\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text,
            "Please help me check the weather and calculate an expression");
  ASSERT_EQ(result.calls.size(), 2);

  const auto& call1 = result.calls[0];
  EXPECT_EQ(call1.tool_index, -1);
  EXPECT_TRUE(call1.name.has_value());
  EXPECT_EQ(call1.name.value(), "get_current_weather");

  nlohmann::json params1 = nlohmann::json::parse(call1.parameters);
  EXPECT_EQ(params1["location"], "Shanghai");

  const auto& call2 = result.calls[1];
  EXPECT_EQ(call2.tool_index, -1);
  EXPECT_TRUE(call2.name.has_value());
  EXPECT_EQ(call2.name.value(), "calculate");

  nlohmann::json params2 = nlohmann::json::parse(call2.parameters);
  EXPECT_EQ(params2["expression"], "2 + 3 * 4");
}

TEST_F(DeepSeekV3DetectorTest, InvalidJsonHandling) {
  std::string text =
      "Test invalid JSON "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": \"Beijing\", "
      "invalid_json}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Test invalid JSON");
  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(DeepSeekV3DetectorTest, EmptyToolCallContent) {
  std::string text =
      "Test empty content "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>\n```"
      "json\n   \t\n  \n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Test empty content");
  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(DeepSeekV3DetectorTest, IncompleteToolCall) {
  std::string text =
      "Incomplete tool call "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": \"Beijing\"}";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Incomplete tool call");
  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(DeepSeekV3DetectorTest, UnknownToolName) {
  std::string text =
      "Unknown tool "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
      "unknown_tool\n```json\n{\"param\": "
      "\"value\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Unknown tool");

  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(DeepSeekV3DetectorTest, ComplexNestedJsonParameters) {
  std::string text =
      "Complex parameter test "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": \"Beijing\", \"options\": "
      "{\"include_forecast\": true, \"days\": 7, \"details\": "
      "[\"temperature\", \"humidity\", "
      "\"wind\"]}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Complex parameter test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_TRUE(params["options"]["include_forecast"]);
  EXPECT_EQ(params["options"]["days"], 7);
  EXPECT_EQ(params["options"]["details"].size(), 3);
}

TEST_F(DeepSeekV3DetectorTest, ToolCallInMiddleOfText) {
  std::string text =
      "Previous text "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
      "calculate\n```json\n{\"expression\": "
      "\"1+1\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜> Following text";

  auto result = detector_.detect_and_parse(text, tools_);
  // as normal_text
  EXPECT_EQ(result.normal_text, "Previous text");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);
  EXPECT_EQ(call.name.value(), "calculate");
}

TEST_F(DeepSeekV3DetectorTest, SpecialCharactersHandling) {
  std::string text =
      "Special characters test "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": \"New York City\", \"note\": "
      "\"Contains "
      "symbols！@#$%^&*()_+=\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Special characters test");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, -1);
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "New York City");
  EXPECT_EQ(params["note"], "Contains symbols！@#$%^&*()_+=");
}

TEST_F(DeepSeekV3DetectorTest, WhitespaceTrimming) {
  std::string text_with_whitespace =
      "  \t\nPrevious text\r\n  "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n```json\n{\"location\": "
      "\"Beijing\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>  \t\r\n";

  auto result = detector_.detect_and_parse(text_with_whitespace, tools_);

  EXPECT_EQ(result.normal_text, "Previous text");

  ASSERT_EQ(result.calls.size(), 1);
  EXPECT_EQ(result.calls[0].tool_index, -1);
}

TEST_F(DeepSeekV3DetectorTest, RegexPatternEdgeCases) {
  std::string text1 =
      "Test "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current\nweather\n```json\n{\"location\": "
      "\"Beijing\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
  auto result1 = detector_.detect_and_parse(text1, tools_);
  EXPECT_EQ(result1.calls.size(), 0);

  std::string text2 =
      "Test "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_"
      "current_weather\n{\"location\": "
      "\"Beijing\"}\n<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
  auto result2 = detector_.detect_and_parse(text2, tools_);
  EXPECT_EQ(result2.calls.size(), 0);
}

TEST_F(DeepSeekV3DetectorTest, MalformedTokensHandling) {
  std::string text1 =
      "Test "
      "<｜tool▁calls▁begi><｜tool▁call▁begin｜>function<｜tool▁sep｜>test\n```"
      "json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
  auto result1 = detector_.detect_and_parse(text1, tools_);
  EXPECT_EQ(result1.normal_text,
            "Test "
            "<｜tool▁calls▁begi><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
            "test\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>");
  EXPECT_EQ(result1.calls.size(), 0);

  std::string text2 =
      "Test "
      "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>test\n`"
      "``json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁en｜>";
  auto result2 = detector_.detect_and_parse(text2, tools_);
  EXPECT_EQ(result2.normal_text, "Test");
  EXPECT_EQ(result2.calls.size(), 0);
}

// ========== Streaming Tests ==========

TEST_F(DeepSeekV3DetectorTest, StreamsFencedCallsWithoutChangingMarkdown) {
  const std::string prefix = "```cpp\nx\n```\n";
  auto first =
      detector_.parse_streaming_increment(prefix + "<｜tool▁calls▁beg", tools_);
  EXPECT_EQ(first.normal_text, prefix);
  auto second = detector_.parse_streaming_increment(
      /*new_text=*/
      "in｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n```"
      "json\n{\n\"city\":\"Tokyo\"}\n``",
      tools_);
  EXPECT_TRUE(second.calls.empty());
  auto last = detector_.parse_streaming_increment(
      /*new_text=*/
      "`<｜tool▁call▁end｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
      "calculate\n```json\n{\"x\":2}\n```<｜tool▁call▁end｜><"
      "｜tool▁calls▁end｜>done",
      tools_);
  ASSERT_EQ(last.calls.size(), 4);
  EXPECT_EQ(last.calls[0].name, "get_current_weather");
  EXPECT_EQ(last.calls[1].parameters, "{\n\"city\":\"Tokyo\"}");
  EXPECT_EQ(last.calls[2].name, "calculate");
  EXPECT_EQ(last.calls[3].tool_index, 1);
  EXPECT_EQ(last.calls[3].parameters, R"({"x":2})");
  EXPECT_EQ(last.normal_text, "done");
}

}  // namespace function_call
}  // namespace xllm

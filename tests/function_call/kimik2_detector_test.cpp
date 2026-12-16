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

#include "kimik2_detector.h"

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace xllm {
namespace function_call {

class KimiK2DetectorTest : public ::testing::Test {
 protected:
  KimiK2Detector detector_;
  const std::vector<JsonTool> tools_ = {
      {"function", {"get_current_weather", "", {}}},
      {"function", {"calculate", "", {}}}};
};

TEST_F(KimiK2DetectorTest, TrimWhitespaceHandling) {
  std::string text_with_whitespace =
      "  \t\nPrevious text\r\n  "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": "
      "\"Beijing\"}<|tool_call_end|><|tool_calls_section_end|>  \t\r\n";

  auto result = detector_.detect_and_parse(text_with_whitespace, tools_);

  EXPECT_EQ(result.normal_text, "  \t\nPrevious text\r\n  ");

  ASSERT_EQ(result.calls.size(), 1);
  EXPECT_EQ(result.calls[0].tool_index, 0);
}

TEST_F(KimiK2DetectorTest, SingleToolCallParsing) {
  std::string text =
      "Please help me check the weather "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": \"Beijing\", "
      "\"unit\": \"celsius\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Please help me check the weather ");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, 0);
  EXPECT_EQ(call.name, "get_current_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_EQ(params["unit"], "celsius");
}

TEST_F(KimiK2DetectorTest, MultipleToolCallsParsing) {
  std::string text =
      "Please help me check the weather and calculate an expression "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": "
      "\"Shanghai\"}<|tool_call_end|><|tool_call_begin|>functions.calculate:1 "
      "<|tool_call_argument_begin|>{\"expression\": \"2 + 3 * "
      "4\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text,
            "Please help me check the weather and calculate an expression ");
  ASSERT_EQ(result.calls.size(), 2);

  const auto& call1 = result.calls[0];
  EXPECT_EQ(call1.tool_index, 0);
  EXPECT_EQ(call1.name, "get_current_weather");

  nlohmann::json params1 = nlohmann::json::parse(call1.parameters);
  EXPECT_EQ(params1["location"], "Shanghai");

  const auto& call2 = result.calls[1];
  EXPECT_EQ(call2.tool_index, 1);
  EXPECT_EQ(call2.name, "calculate");

  nlohmann::json params2 = nlohmann::json::parse(call2.parameters);
  EXPECT_EQ(params2["expression"], "2 + 3 * 4");
}

TEST_F(KimiK2DetectorTest, InvalidJsonHandling) {
  std::string text =
      "Test invalid JSON "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": \"Beijing\", "
      "invalid_json}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Test invalid JSON ");
  // JSON validation to higher levels
  ASSERT_EQ(result.calls.size(), 1);
  EXPECT_EQ(result.calls[0].name.value(), "get_current_weather");
}

TEST_F(KimiK2DetectorTest, EmptyToolCallContent) {
  std::string text =
      "Test empty content "
      "<|tool_calls_section_begin|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Test empty content ");
  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(KimiK2DetectorTest, IncompleteToolCall) {
  std::string text =
      "Incomplete tool call "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Incomplete tool call ");
  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(KimiK2DetectorTest, UnknownToolName) {
  std::string text =
      "Unknown tool "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.unknown_tool:0 "
      "<|tool_call_argument_begin|>{\"param\": "
      "\"value\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Unknown tool ");
  // known
  ASSERT_EQ(result.calls.size(), 1);
  EXPECT_EQ(result.calls[0].name.value(), "unknown_tool");
}

TEST_F(KimiK2DetectorTest, ComplexNestedJsonParameters) {
  std::string text =
      "Complex parameter test "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": \"Beijing\", "
      "\"options\": {\"include_forecast\": true, \"days\": 7, \"details\": "
      "[\"temperature\", \"humidity\", "
      "\"wind\"]}}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Complex parameter test ");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, 0);

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_TRUE(params["options"]["include_forecast"]);
  EXPECT_EQ(params["options"]["days"], 7);
  EXPECT_EQ(params["options"]["details"].size(), 3);
}

TEST_F(KimiK2DetectorTest, ToolCallInMiddleOfText) {
  std::string text =
      "Previous text "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.calculate:0 "
      "<|tool_call_argument_begin|>{\"expression\": "
      "\"1+1\"}<|tool_call_end|><|tool_calls_section_end|> Following text";

  auto result = detector_.detect_and_parse(text, tools_);
  // section is preserved as normal_text
  EXPECT_EQ(result.normal_text, "Previous text ");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, 0);
  EXPECT_EQ(call.name.value(), "calculate");
}

TEST_F(KimiK2DetectorTest, SpecialCharactersHandling) {
  std::string text =
      "Special characters test "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": \"New York City\", "
      "\"note\": \"Contains "
      "symbols！@#$%^&*()_+=\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Special characters test ");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, 0);
  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "New York City");
  EXPECT_EQ(params["note"], "Contains symbols！@#$%^&*()_+=");
}

TEST_F(KimiK2DetectorTest, FunctionNameExtraction) {
  std::string text =
      "Function name test "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.my_custom_"
      "function:5 <|tool_call_argument_begin|>{\"param\": "
      "\"value\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Function name test ");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, 5);
  EXPECT_EQ(call.name.value(), "my_custom_function");
}

TEST_F(KimiK2DetectorTest, MalformedFunctionIdHandling) {
  std::string text =
      "Malformed ID test "
      "<|tool_calls_section_begin|><|tool_call_begin|>invalid_format "
      "<|tool_call_argument_begin|>{\"param\": "
      "\"value\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Malformed ID test ");

  EXPECT_EQ(result.calls.size(), 0);
}

TEST_F(KimiK2DetectorTest, MalformedButMatchingFunctionId) {
  std::string text =
      "Malformed but matching test "
      "<|tool_calls_section_begin|><|tool_call_begin|>invalid.format:0 "
      "<|tool_call_argument_begin|>{\"param\": "
      "\"value\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Malformed but matching test ");

  ASSERT_EQ(result.calls.size(), 1);
  const auto& call = result.calls[0];
  EXPECT_EQ(call.name, "");
  EXPECT_EQ(call.tool_index, 0);
}

TEST_F(KimiK2DetectorTest, MultipleSections) {
  std::string text =
      "First section "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": "
      "\"Beijing\"}<|tool_call_end|><|tool_calls_section_end|> Middle text "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.calculate:1 "
      "<|tool_call_argument_begin|>{\"expression\": "
      "\"1+1\"}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "First section ");

  ASSERT_EQ(result.calls.size(), 2);

  EXPECT_EQ(result.calls[0].name.value(), "get_current_weather");
  EXPECT_EQ(result.calls[1].name.value(), "calculate");
}

TEST_F(KimiK2DetectorTest, NestedBracesInJson) {
  std::string text =
      "Nested braces test "
      "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_"
      "weather:0 <|tool_call_argument_begin|>{\"location\": \"Beijing\", "
      "\"config\": {\"nested\": {\"deep\": "
      "\"value\"}}}<|tool_call_end|><|tool_calls_section_end|>";

  auto result = detector_.detect_and_parse(text, tools_);

  EXPECT_EQ(result.normal_text, "Nested braces test ");
  ASSERT_EQ(result.calls.size(), 1);

  const auto& call = result.calls[0];
  EXPECT_EQ(call.tool_index, 0);
  EXPECT_EQ(call.name.value(), "get_current_weather");

  nlohmann::json params = nlohmann::json::parse(call.parameters);
  EXPECT_EQ(params["location"], "Beijing");
  EXPECT_EQ(params["config"]["nested"]["deep"], "value");
}

TEST_F(KimiK2DetectorTest, StreamsSplitArgumentsAndNextCallInOneChunk) {
  auto first = detector_.parse_streaming_increment(
      /*new_text=*/
      R"(Weather <|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_weather:0 <|tool_call_argument_begin|>{"city":)",
      tools_);
  EXPECT_EQ(first.normal_text, "Weather ");
  ASSERT_EQ(first.calls.size(), 2);
  EXPECT_EQ(first.calls[0].name, "get_current_weather");
  EXPECT_EQ(first.calls[1].parameters, R"({"city":)");
  auto last = detector_.parse_streaming_increment(
      /*new_text=*/
      R"("Tokyo"}<|tool_call_end|><|tool_call_begin|>functions.calculate:1 <|tool_call_argument_begin|>{"x":2}<|tool_call_end|><|tool_calls_section_end|>)",
      tools_);
  ASSERT_EQ(last.calls.size(), 3);
  EXPECT_EQ(last.calls[0].tool_index, 0);
  EXPECT_EQ(last.calls[0].parameters, R"("Tokyo"})");
  EXPECT_EQ(last.calls[1].name, "calculate");
  EXPECT_EQ(last.calls[2].tool_index, 1);
  EXPECT_EQ(last.calls[2].parameters, R"({"x":2})");
}

}  // namespace function_call
}  // namespace xllm

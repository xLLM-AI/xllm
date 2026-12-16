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

#include <glog/logging.h>
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string_view>

#include "function_call/function_call_parser.h"

namespace xllm {
namespace function_call {
namespace {

constexpr char kWeather[] = "get_weather";

JsonTool make_tool(const std::string& name) {
  return JsonTool(
      /*type=*/"function",
      JsonFunction(name,
                   /*description=*/"test tool",
                   nlohmann::json{{"type", "object"}}));
}

constexpr const char* kResponseEnd = "<|close|>response<|sep|>";
constexpr const char* kToolsStart = "<|open|>tools<|sep|>";
constexpr const char* kToolsEnd = "<|close|>tools<|sep|>";
constexpr const char* kMessageEnd = "<|close|>message<|sep|>";
constexpr const char* kEndOfMessage = "<|end_of_msg|>";

TEST(KimiK3DetectorTest, ParsesJsonAndTypedArguments) {
  KimiK3Detector detector;
  const std::vector<JsonTool> tools = {make_tool(kWeather),
                                       make_tool(/*name=*/"calculate")};
  const std::string text =
      "The answer" + std::string(kResponseEnd) + kToolsStart +
      "<|open|>call tool=\"get_weather\" index=\"1\"<|sep|>"
      "<|open|>json type=\"object\"<|sep|>{\"city\": \"Beijing\"}"
      "<|close|>json<|sep|><|close|>call<|sep|>"
      "<|open|>call tool=\"calculate\" index=\"2\"<|sep|>"
      "<|open|>argument key=\"value\" type=\"number\"<|sep|>3"
      "<|close|>argument<|sep|><|close|>call<|sep|>" +
      std::string(kToolsEnd) + kMessageEnd + kEndOfMessage;

  const auto result = detector.detect_and_parse(text, tools);
  ASSERT_EQ(result.normal_text, "The answer");
  ASSERT_EQ(result.calls.size(), 2);
  EXPECT_EQ(result.calls[0].tool_index, 0);
  EXPECT_EQ(result.calls[0].name, "get_weather");
  EXPECT_EQ(nlohmann::json::parse(result.calls[0].parameters)["city"],
            "Beijing");
  EXPECT_EQ(result.calls[1].tool_index, 1);
  EXPECT_EQ(result.calls[1].name, "calculate");
  EXPECT_EQ(nlohmann::json::parse(result.calls[1].parameters)["value"], 3);
}

std::string tool_message(const std::string& arguments) {
  return std::string(kResponseEnd) + kToolsStart +
         "<|open|>call tool=\"get_weather\" index=\"1\"<|sep|>"
         "<|open|>json type=\"object\"<|sep|>" +
         arguments + "<|close|>json<|sep|><|close|>call<|sep|>" + kToolsEnd +
         kMessageEnd;
}

TEST(KimiK3DetectorTest, StreamingMatchesAtEveryByteBoundary) {
  const std::vector<JsonTool> tools = {make_tool(kWeather)};
  const std::string text =
      "<|open|>response<|sep|>  answer\n" +
      tool_message(/*arguments=*/R"({"city":"北京","nested":{"city":1}})") +
      kEndOfMessage;
  KimiK3Detector reference;
  const auto expected = reference.detect_and_parse(text, tools);
  ASSERT_EQ(expected.calls.size(), 1);
  for (size_t split = 0; split <= text.size(); ++split) {
    KimiK3Detector detector;
    auto first = detector.parse_streaming_increment(
        text.substr(/*pos=*/0, split), tools);
    auto second = detector.parse_streaming_increment(text.substr(split), tools);
    EXPECT_EQ(first.normal_text + second.normal_text, expected.normal_text)
        << split;
    first.calls.insert(
        first.calls.end(), second.calls.begin(), second.calls.end());
    ASSERT_EQ(first.calls.size(), 1) << split;
    EXPECT_EQ(first.calls[0].parameters, expected.calls[0].parameters) << split;
  }
  KimiK3Detector detector;
  std::string content;
  size_t calls = 0;
  for (char ch : text) {
    auto delta =
        detector.parse_streaming_increment(std::string(/*count=*/1, ch), tools);
    content += delta.normal_text;
    calls += delta.calls.size();
  }
  EXPECT_EQ(content, expected.normal_text);
  EXPECT_EQ(calls, 1);
}

TEST(KimiK3DetectorTest, ReturnsTruncatedResponseButNotIncompleteCalls) {
  KimiK3Detector detector;
  EXPECT_EQ(
      detector.detect_and_parse(/*text=*/"  partial answer", {}).normal_text,
      "  partial answer");
  EXPECT_EQ(
      detector.detect_and_parse(/*text=*/"answer<|close|>res", {}).normal_text,
      "answer");
  for (const std::string text :
       {"<|open|>response<|sep|>", "answer<|close|>res", "  partial answer"}) {
    for (size_t split = 0; split <= text.size(); ++split) {
      KimiK3Detector stream;
      auto first =
          stream.parse_streaming_increment(text.substr(/*pos=*/0, split), {});
      auto second = stream.parse_streaming_increment(text.substr(split), {});
      EXPECT_EQ(first.normal_text + second.normal_text + stream.finish_text(),
                detector.detect_and_parse(text, {}).normal_text)
          << split;
    }
  }
  auto text = tool_message(/*arguments=*/"{}");
  text.resize(text.find(kToolsEnd));
  EXPECT_TRUE(
      detector.detect_and_parse(text, {make_tool(kWeather)}).calls.empty());
  text = tool_message(/*arguments=*/"{}");
  text.resize(text.find(kMessageEnd));
  EXPECT_TRUE(
      detector.detect_and_parse(text, {make_tool(kWeather)}).calls.empty());
}

TEST(KimiK3DetectorTest, MalformedLaterCallDoesNotExecuteValidPrefix) {
  const std::vector<JsonTool> tools = {make_tool(kWeather)};
  std::string text = "answer" + tool_message(/*arguments=*/"{}");
  const std::string invalid_call =
      "<|open|>call tool=\"get_weather\" index=\"2\"<|sep|>"
      "<|open|>json type=\"object\"<|sep|>bad JSON"
      "<|close|>json<|sep|><|close|>call<|sep|>";
  text.insert(text.find(kToolsEnd), invalid_call);
  KimiK3Detector detector;
  const auto result = detector.detect_and_parse(text, tools);
  EXPECT_EQ(result.normal_text, "answer");
  EXPECT_TRUE(result.calls.empty());
  for (size_t split = 0; split <= text.size(); ++split) {
    KimiK3Detector streaming;
    const auto first = streaming.parse_streaming_increment(
        text.substr(/*pos=*/0, split), tools);
    const auto second =
        streaming.parse_streaming_increment(text.substr(split), tools);
    EXPECT_EQ(first.normal_text + second.normal_text, "answer");
    EXPECT_TRUE(first.calls.empty());
    EXPECT_TRUE(second.calls.empty());
  }
}

}  // namespace
}  // namespace function_call
}  // namespace xllm

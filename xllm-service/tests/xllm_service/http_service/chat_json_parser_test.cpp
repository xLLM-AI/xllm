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

#include "http_service/chat_json_parser.h"

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

namespace xllm_service {
namespace {

nlohmann::json parse(const std::string& json_str) {
  return nlohmann::json::parse(json_str);
}

void expect_json(const std::string& input, const std::string& expected) {
  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(parse(result.json), parse(expected));
}

void expect_error(const std::string& input, const std::string& error) {
  auto result = normalize_chat_json(input);
  EXPECT_FALSE(result.ok);
  EXPECT_NE(result.error.find(error), std::string::npos) << result.error;
}

TEST(ChatJsonParserTest, StringContentPassesThrough) {
  std::string input = R"({
    "model": "test",
    "temperature": 0.5,
    "min_tokens": 300,
    "seed": 0,
    "messages": [{"role": "user", "content": "hello"}]
  })";
  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_FALSE(result.has_image);
  EXPECT_EQ(parse(result.json), parse(input));
  EXPECT_EQ(result.request, parse(input));
}

TEST(ChatJsonParserTest, ReusesAssistantResponseAsHistory) {
  const auto result = normalize_chat_json(R"({
    "temperature": 0,
    "messages": [
      {"role":"assistant","content":"42","reasoning":"six times seven"},
      {"role":"user","content":"And doubled?"}
    ]})");
  ASSERT_TRUE(result.ok) << result.error;
  const auto& history = result.request.at("messages")[0];
  EXPECT_EQ(history.at("reasoning_content"), "six times seven");
  EXPECT_EQ(parse(result.json).at("messages")[0], history);
}

TEST(ChatJsonParserTest, DefaultsMissingTemperatureToOne) {
  std::string input = R"({
    "model": "test",
    "messages": [{"role": "user", "content": "hello"}]
  })";

  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(parse(result.json)["temperature"], 1.0);
}

TEST(ChatJsonParserTest, DefaultsNullTemperatureToOne) {
  std::string input = R"({
    "model": "test",
    "temperature": null,
    "messages": [{"role": "user", "content": "hello"}]
  })";

  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(parse(result.json)["temperature"], 1.0);
}

TEST(ChatJsonParserTest, PreservesExplicitZeroTemperature) {
  std::string input = R"({
    "model": "test",
    "temperature": 0,
    "messages": [{"role": "user", "content": "hello"}]
  })";
  expect_json(input, input);
}

TEST(ChatJsonParserTest, MapsReasoningEffortToTemplateKwargs) {
  std::string input = R"({
    "model": "test",
    "temperature": 0.5,
    "reasoning_effort": "high",
    "messages": [{"role": "user", "content": "hello"}]
  })";

  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  auto json = parse(result.json);
  EXPECT_EQ(json["chat_template_kwargs"]["reasoning_effort"], "high");
}

TEST(ChatJsonParserTest, MapsReasoningEffortWhenTemplateKwargsIsNull) {
  std::string input = R"({
    "model": "test",
    "temperature": 0.5,
    "reasoning_effort": "none",
    "chat_template_kwargs": null,
    "messages": [{"role": "user", "content": "hello"}]
  })";

  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  auto json = parse(result.json);
  EXPECT_TRUE(json["chat_template_kwargs"].is_object());
  EXPECT_EQ(json["chat_template_kwargs"]["reasoning_effort"], "none");
}

TEST(ChatJsonParserTest, MergesReasoningEffortIntoTemplateKwargs) {
  std::string input = R"({
    "model": "test",
    "temperature": 0.5,
    "reasoning_effort": "max",
    "chat_template_kwargs": {"enable_thinking": true},
    "messages": [{"role": "user", "content": "hello"}]
  })";

  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  auto json = parse(result.json);
  EXPECT_EQ(json["chat_template_kwargs"]["enable_thinking"], true);
  EXPECT_EQ(json["chat_template_kwargs"]["reasoning_effort"], "max");
}

TEST(ChatJsonParserTest, TopLevelReasoningEffortOverridesTemplateKwarg) {
  std::string input = R"({
    "model": "test",
    "temperature": 0.5,
    "reasoning_effort": "low",
    "chat_template_kwargs": {"reasoning_effort": "high"},
    "messages": [{"role": "user", "content": "hello"}]
  })";

  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(parse(result.json)["chat_template_kwargs"]["reasoning_effort"],
            "low");
}

TEST(ChatJsonParserTest, SingleTextItemCombined) {
  std::string input = R"({
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
  })";
  std::string expected = R"({
    "temperature": 1.0,
    "messages": [{"role": "user", "content": "hello"}]
  })";
  expect_json(input, expected);
}

TEST(ChatJsonParserTest, MultipleTextItemsUseNewline) {
  std::string input = R"({
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "hello"},
        {"type": "text", "text": "world"}
      ]
    }]
  })";
  std::string expected = R"({
    "temperature": 1.0,
    "messages": [{"role": "user", "content": "hello\nworld"}]
  })";
  expect_json(input, expected);
}

TEST(ChatJsonParserTest, MultipleMessagesMixedContent) {
  std::string input = R"({
    "messages": [
      {"role": "system", "content": "plain"},
      {"role": "user", "content": [{"type": "text", "text": "array"}]}
    ]
  })";
  std::string expected = R"({
    "temperature": 1.0,
    "messages": [
      {"role": "system", "content": "plain"},
      {"role": "user", "content": "array"}
    ]
  })";
  expect_json(input, expected);
}

TEST(ChatJsonParserTest, EmptyArrayBecomesEmptyString) {
  std::string input = R"({
    "messages": [{"role": "user", "content": []}]
  })";
  std::string expected = R"({
    "temperature": 1.0,
    "messages": [{"role": "user", "content": ""}]
  })";
  expect_json(input, expected);
}

TEST(ChatJsonParserTest, PreservesOtherFields) {
  std::string input = R"({
    "model": "test",
    "temperature": 0.5,
    "stream": true,
    "chat_template_kwargs": {"enable_thinking": false},
    "tool_choice": "auto",
    "tools": [{"type": "function", "function": {"name": "f"}}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
  })";
  auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  auto json = parse(result.json);
  EXPECT_EQ(json["model"], "test");
  EXPECT_EQ(json["stream"], true);
  EXPECT_EQ(json["chat_template_kwargs"]["enable_thinking"], false);
  EXPECT_EQ(json["tool_choice"], "auto");
  EXPECT_EQ(json["tools"][0]["function"]["name"], "f");
  EXPECT_EQ(json["messages"][0]["content"], "hello");
}

TEST(ChatJsonParserTest, InvalidJsonReturnsError) {
  expect_error("{", "Invalid JSON format");
}

TEST(ChatJsonParserTest, NonObjectMessageReturnsError) {
  expect_error(R"({"messages": ["bad"]})", "Message in 'messages'");
}

TEST(ChatJsonParserTest, NonObjectItemReturnsError) {
  expect_error(R"({"messages": [{"content": ["bad"]}]})", "Content array item");
}

TEST(ChatJsonParserTest, MissingTypeReturnsError) {
  expect_error(R"({"messages": [{"content": [{"text": "hello"}]}]})",
               "Content array item type");
}

TEST(ChatJsonParserTest, PreservesImageChatForPrefill) {
  const std::string input = R"({
    "model": "test",
    "stream": true,
    "tool_choice": {"type":"function","function":{"name":"identify"}},
    "stop": "END",
    "messages": [
      {"role": "system", "content": "Describe images."},
      {"role": "user", "content": [
        {"type": "text", "text": "What color is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
      ]}
    ]
  })";
  const auto result = normalize_chat_json(input);
  ASSERT_TRUE(result.ok) << result.error;
  const auto envelope = parse(result.json);
  EXPECT_EQ(envelope["model"], "test");
  EXPECT_EQ(envelope["stream"], true);
  EXPECT_FALSE(envelope.contains("messages"));
  EXPECT_TRUE(result.has_image);
  EXPECT_TRUE(envelope["tool_choice"].is_string());
  EXPECT_FALSE(envelope.contains("stop"));
  EXPECT_EQ(result.request["tool_choice"], parse(input)["tool_choice"]);
  EXPECT_EQ(result.request["stop"], "END");
  EXPECT_EQ(result.request["messages"], parse(input)["messages"]);
  EXPECT_EQ(result.request["temperature"], 1.0);
}

TEST(ChatJsonParserTest, MissingImageUrlReturnsError) {
  expect_error(
      R"({"messages": [{"content": [{"type": "image_url", "image_url": {}}]}]})",
      "Missing or invalid 'image_url.url'");
}

TEST(ChatJsonParserTest, MissingTextReturnsError) {
  expect_error(R"({"messages": [{"content": [{"type": "text"}]}]})",
               "Missing or invalid 'text'");
}

TEST(ChatJsonParserTest, NonStringTextReturnsError) {
  expect_error(R"({"messages": [{"content": [{"type": "text", "text": 1}]}]})",
               "Missing or invalid 'text'");
}

}  // namespace
}  // namespace xllm_service

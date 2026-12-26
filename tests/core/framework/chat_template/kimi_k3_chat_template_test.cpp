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

#include "core/framework/chat_template/kimi_k3_chat_template.h"

#include <gtest/gtest.h>

namespace xllm {
namespace {

TEST(KimiK3ChatTemplateTest, KeepsVideoPlaceholdersInMediaOrder) {
  KimiK3ChatTemplate chat_template(TokenizerArgs{});
  for (const std::string type : {"video", "video_url", "video_embedding"}) {
    const ChatMessages messages = {Message(
        /*role=*/"user",
        MMContentVec{
            MMContent(/*type=*/"image_url", ImageURL{}),
            MMContent(type, VideoURL{}),
            MMContent(/*type=*/"text", std::string(/*s=*/"describe"))})};
    const auto prompt = chat_template.apply(messages);
    ASSERT_TRUE(prompt.has_value());
    EXPECT_NE(
        prompt->find(
            /*str=*/
            "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"
            "<|media_begin|>video<|media_content|><|media_pad|><|media_end|>"
            "describe"),
        std::string::npos);
  }
}

TEST(KimiK3ChatTemplateTest, ResolvesToolResultNameFromToolCallId) {
  KimiK3ChatTemplate chat_template(TokenizerArgs{});
  Message assistant("assistant", "");
  Message::ToolCall tool_call;
  tool_call.id = "call_123";
  tool_call.type = "function";
  tool_call.function.name = "get_weather";
  tool_call.function.arguments = R"({"city":"Beijing"})";
  assistant.tool_calls = Message::ToolCallVec{tool_call};
  Message tool_result("tool", R"({"temperature":20})");
  tool_result.tool_call_id = "call_123";
  ChatMessages messages = {
      Message(/*role=*/"user", /*content=*/"weather?"), assistant, tool_result};
  nlohmann::ordered_json kwargs = {{"thinking", false}};

  const auto prompt = chat_template.apply(messages, {}, kwargs);

  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(prompt->find(/*str=*/"<|open|>message role=\"tool\" "
                                 "tool=\"get_weather\" index=\"1\"<|sep|>"),
            std::string::npos);
  EXPECT_EQ(prompt->find(/*str=*/"tool=\"call_123\""), std::string::npos);
}

TEST(KimiK3ChatTemplateTest, PreservesCheckpointAttributeEscaping) {
  KimiK3ChatTemplate chat_template(TokenizerArgs{});
  Message assistant("assistant", "");
  Message::ToolCall tool_call;
  tool_call.id = "call_123";
  tool_call.function.name = "x&\"";
  assistant.tool_calls = Message::ToolCallVec{tool_call};
  Message result("tool", "done");
  result.tool_call_id = "call_123";
  const auto prompt = chat_template.apply({assistant, result});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_NE(
      prompt->find(/*str=*/"<|open|>call tool=\"x&amp;&quot;\" index=\"1\""),
      std::string::npos);
  EXPECT_NE(prompt->find(
                /*str=*/"<|open|>message role=\"tool\" tool=\"x&amp;&quot;\""),
            std::string::npos);
}

}  // namespace
}  // namespace xllm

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

#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "api_service/chat_response_builder.h"
#include "api_service/stream_output_parser.h"
#include "core/framework/chat_template/kimi_k3_chat_template.h"
#include "function_call/function_call_parser.h"

namespace xllm {
namespace {

constexpr char kModelType[] = "kimi_k3";

TEST(KimiK3OutputProtocolTest, NoToolsSequencesKeepIndependentEnvelopeState) {
  StreamOutputParser parser({}, "kimi_k3", "kimi_k3", false);
  EXPECT_TRUE(parser.is_tool_call());
  const auto feed = [&parser](size_t index, const std::string& chunk) {
    const auto reasoning =
        parser.get_reasoning_parser(index)->parse_stream_chunk(chunk);
    if (!reasoning.normal_text.has_value()) {
      return std::string();
    }
    return parser.get_tool_call_parser(index)
        ->parse_streaming_increment(*reasoning.normal_text)
        .normal_text;
  };

  EXPECT_EQ(feed(/*index=*/0, /*chunk=*/"<|open|>response<|sep|>first<|cl"),
            "first");
  EXPECT_EQ(
      feed(/*index=*/1,
           /*chunk=*/"<|open|>response<|sep|>second<|close|>response<|sep|>"
                     "<|close|>message<|sep|>"),
      "second");
  EXPECT_TRUE(
      feed(/*index=*/0, /*chunk=*/"ose|>response<|sep|><|close|>message<|sep|>")
          .empty());
}

TEST(KimiK3OutputProtocolTest, ThinkingMatchesTemplateAndParserChain) {
  const std::vector<std::pair<nlohmann::ordered_json, bool>> cases = {
      {nlohmann::ordered_json::object(), true},
      {{{"thinking", false}}, false},
      {{{"thinking", true}}, true},
      {{{"thinking", "false"}}, false},
      {{{"thinking", 0}}, false},
      {{{"thinking", nullptr}}, false},
      {{{"thinking", "false"}, {"enable_thinking", true}}, true},
      {{{"enable_thinking", false}}, false},
      {{{"enable_thinking", true}}, true},
      {{{"thinking", false}, {"enable_thinking", true}}, true},
      {{{"thinking", true}, {"enable_thinking", false}}, true}};
  for (const auto& [kwargs, thinking] : cases) {
    const bool force_reasoning =
        api_service::get_enable_thinking_from_request(kwargs, kModelType);
    EXPECT_EQ(force_reasoning, thinking);
    KimiK3ChatTemplate chat_template(TokenizerArgs{});
    const auto prompt = chat_template.apply(
        {Message(/*role=*/"user", /*content=*/"hello")}, {}, kwargs);
    ASSERT_TRUE(prompt.has_value());
    EXPECT_TRUE(prompt->ends_with(thinking ? "<|open|>think<|sep|>"
                                           : "<|open|>response<|sep|>"));
    const std::string text =
        (thinking ? "plan<|close|>think<|sep|><|open|>response<|sep|>" : "") +
        std::string(
            /*s=*/"answer<|close|>response<|sep|> \n<|close|>message<|sep|>");
    ReasoningParser non_stream("kimi_k3", false, force_reasoning);
    const auto expected = non_stream.parse_non_stream(text);
    EXPECT_EQ(expected.normal_text,
              (thinking ? "<|open|>response<|sep|>" : "") +
                  std::string(/*s=*/"answer<|close|>response<|sep|> \n"
                                    "<|close|>message<|sep|>"));
    EXPECT_EQ(expected.reasoning_text.value_or(""), thinking ? "plan" : "");
    const auto visible = api_service::process_tool_calls(
        *expected.normal_text, {}, kModelType, /*finish_reason=*/"stop");
    EXPECT_EQ(visible.text, "answer");
    StreamOutputParser streaming({}, "kimi_k3", "kimi_k3", force_reasoning);
    EXPECT_TRUE(streaming.is_tool_call());
    const auto result =
        streaming.get_reasoning_parser(/*index=*/0)->parse_stream_chunk(text);
    ASSERT_TRUE(result.normal_text.has_value());
    EXPECT_EQ(streaming.get_tool_call_parser(/*index=*/0)
                  ->parse_streaming_increment(*result.normal_text)
                  .normal_text,
              visible.text);
    EXPECT_EQ(result.reasoning_text.value_or(""),
              expected.reasoning_text.value_or(""));
  }
}

}  // namespace
}  // namespace xllm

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
#include "core/framework/request/request_params.h"
#include "function_call/function_call_parser.h"

namespace xllm {
namespace {

constexpr char kModelType[] = "kimi_k3";

TEST(KimiK3OutputProtocolTest, NoToolsSequencesKeepIndependentEnvelopeState) {
  StreamOutputParser parser({}, "kimi_k3", "kimi_k3", false);
  EXPECT_TRUE(parser.is_tool_call());
  const auto feed = [&parser](size_t index, const std::string& chunk) {
    const auto reasoning =
        parser.get_reasoning_parser(index)->parse_streaming_increment(chunk);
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
      {{{"thinking", "false"}}, false},
      {{{"enable_thinking", false}}, false},
      {{{"thinking", false}, {"enable_thinking", true}}, true},
      {{{"thinking", true}, {"enable_thinking", false}}, true}};
  KimiK3ChatTemplate chat_template(TokenizerArgs{});
  RequestParams params;
  for (const auto& [kwargs, thinking] : cases) {
    params.chat_template_kwargs = kwargs;
    const bool force_reasoning = params.thinking_enabled(kModelType);
    EXPECT_EQ(force_reasoning, thinking);
    const auto result_with_mode = chat_template.apply_with_generation_mode(
        {Message(/*role=*/"user", /*content=*/"hello")}, {}, kwargs);
    ASSERT_TRUE(result_with_mode.has_value());
    EXPECT_EQ(result_with_mode->generation_mode,
              thinking ? ChatTemplateGenerationMode::REASONING
                       : ChatTemplateGenerationMode::CHAT);
    const std::string prefix = thinking ? "plan<|close|>" : "";
    std::string tail = thinking ? "think<|sep|><|open|>response<|sep|>" : "";
    tail += "answer<|close|>response<|sep|> \n<|close|>message<|sep|>";
    proto::ChatChoice choice;
    SequenceOutput output;
    output.text = prefix + tail;
    api_service::set_chat_message(
        choice, output, {}, kModelType, kModelType, force_reasoning);
    EXPECT_EQ(choice.message().content(), "answer");
    EXPECT_EQ(choice.message().reasoning_content(), thinking ? "plan" : "");
    StreamOutputParser streaming({}, "kimi_k3", "kimi_k3", force_reasoning);
    auto* parser = streaming.get_reasoning_parser(/*index=*/0);
    const auto first = parser->parse_streaming_increment(prefix);
    const auto result = parser->parse_streaming_increment(tail);
    ASSERT_TRUE(result.normal_text.has_value());
    EXPECT_EQ(streaming.get_tool_call_parser(/*index=*/0)
                  ->parse_streaming_increment(*result.normal_text)
                  .normal_text,
              choice.message().content());
    EXPECT_EQ(
        first.reasoning_text.value_or("") + result.reasoning_text.value_or(""),
        choice.message().reasoning_content());
  }
}

}  // namespace
}  // namespace xllm

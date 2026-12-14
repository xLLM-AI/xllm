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

#include "core/framework/chat_template/glm53_chat_template.h"

#include <gtest/gtest.h>

namespace xllm {
namespace {

TEST(Glm53ChatTemplateTest, PreservesSystemAndUserWhitespaceAndGenerationMode) {
  const Glm53ChatTemplate renderer;
  const ChatMessages messages = {{"system", " 中文\n"}, {"user", " hello "}};
  const auto result = renderer.apply_with_generation_mode(
      messages, {}, {{"reasoning_effort", "low"}, {"enable_thinking", false}});
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->prompt.text(),
            "[gMASK]<sop><|system|>Reasoning Effort: Low"
            "<|system|> 中文\n<|user|> hello <|assistant|><think>");
  EXPECT_EQ(result->generation_mode, ChatTemplateGenerationMode::REASONING);
  EXPECT_EQ(renderer.apply(messages,
                           {},
                           {{"reasoning_effort", "medium"},
                            {"add_generation_prompt", false}}),
            "[gMASK]<sop><|system|>Reasoning Effort: Max"
            "<|system|> 中文\n<|user|> hello ");
}

TEST(Glm53ChatTemplateTest, ClearsOnlyReasoningBeforeLastUser) {
  ChatMessages messages = {{"user", "first"},
                           {"assistant", "before<think>old</think>  A "},
                           {"user", "next"},
                           {"assistant", "\u3000B\u00a0"}};
  messages.back().reasoning_content = " keep ";
  const Glm53ChatTemplate renderer;
  EXPECT_EQ(
      renderer.apply(messages,
                     {},
                     {{"clear_thinking", true}, {"reasoning_effort", "high"}}),
      "[gMASK]<sop><|system|>Reasoning Effort: High"
      "<|user|>first<|assistant|><think></think>A"
      "<|user|>next<|assistant|><think> keep </think>B<|assistant|><think>");
}

TEST(Glm53ChatTemplateTest, ExplicitEmptyReasoningOverridesInlineMarkers) {
  ChatMessages messages = {
      {"assistant", "foo<think>why</think>x</think> tail "},
      {"assistant", "<think>literal</think>"}};
  messages.back().reasoning_content = "";
  const Glm53ChatTemplate renderer;
  EXPECT_EQ(renderer.apply(
                messages,
                {},
                {{"clear_thinking", true}, {"add_generation_prompt", false}}),
            "[gMASK]<sop><|system|>Reasoning Effort: Max"
            "<|assistant|><think>why</think>tail"
            "<|assistant|><think></think><think>literal</think>");
}

TEST(Glm53ChatTemplateTest, RendersVisibleDefinitionsInSchemaOrder) {
  const JsonTool visible{
      "function",
      {"lookup", "查找<&>", {{"type", "object"}, {"required", {"z", "a"}}}}};
  JsonTool hidden{"function", {"hidden", "", {}}};
  hidden.function.defer_loading = true;
  const Glm53ChatTemplate renderer;
  const auto prompt =
      renderer.apply({{"user", "question"}}, {visible, hidden}, {});
  ASSERT_TRUE(prompt.has_value());
  EXPECT_EQ(
      *prompt,
      "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>\n# Tools\n\n"
      "You may call one or more functions to assist with the user query.\n\n"
      "You are provided with function signatures within <tools></tools> XML "
      "tags:\n"
      "<tools>\n"
      R"({"name": "lookup", "description": "查找<&>", "parameters": {"type": "object", "required": ["z", "a"]}})"
      "\n</tools>\n\nFor each function call, output the function name and "
      "arguments "
      "within the following XML format:\n"
      "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"
      "<arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
      "<arg_value>{arg-value-2}</arg_value>...</tool_call>"
      "<|user|>question<|assistant|><think>");
}

TEST(Glm53ChatTemplateTest, OrdersPartialToolResultsByCallId) {
  ChatMessages messages = {{"assistant", ""}, {"tool", "C"}, {"tool", "A"}};
  messages[0].tool_calls = Message::ToolCallVec{
      {"a",
       "function",
       {"lookup", R"({"z":"中文<&>","a":{"b":[1,true,null,1e-6,1.0],"a":0}})"}},
      {"b", "function", {"middle", ""}},
      {"c", "function", {"last", "{}"}}};
  messages[1].tool_call_id = "c";
  messages[2].tool_call_id = "a";
  const Glm53ChatTemplate renderer;
  EXPECT_EQ(
      renderer.apply(messages),
      "[gMASK]<sop><|system|>Reasoning Effort: Max<|assistant|><think></think>"
      "<tool_call>lookup<arg_key>z</arg_key><arg_value>中文<&></arg_value>"
      "<arg_key>a</arg_key><arg_value>"
      R"({"b": [1, true, null, 1e-06, 1.0], "a": 0})"
      "</arg_value></tool_call><tool_call>middle</tool_call><tool_call>last</"
      "tool_call>"
      "<|observation|><tool_response>A</tool_response><tool_response>C</"
      "tool_response>"
      "<|assistant|><think>");
}

TEST(Glm53ChatTemplateTest, AmbiguousIdsKeepEntireBlockInInputOrder) {
  ChatMessages messages = {
      {"assistant", ""}, {"tool", "B"}, {"tool", "A"}, {"tool", "extra"}};
  messages[0].tool_calls =
      Message::ToolCallVec{{"a", "function", {"one", ""}},
                           {"b", "function", {"two", ""}},
                           {"c", "function", {"three", ""}}};
  messages[1].tool_call_id = "b";
  messages[2].tool_call_id = "a";
  const Glm53ChatTemplate renderer;
  const auto check_input_order = [&] {
    const auto prompt = renderer.apply(messages);
    ASSERT_TRUE(prompt.has_value());
    EXPECT_TRUE(prompt->ends_with(
        "<|observation|><tool_response>B</tool_response><tool_response>A</"
        "tool_response>"
        "<tool_response>extra</tool_response><|assistant|><think>"));
  };
  check_input_order();
  for (const char* id : {"", "b", "unknown"}) {
    messages[3].tool_call_id = id;
    check_input_order();
  }
  messages[3].tool_call_id = "c";
  messages[0].tool_calls->push_back({"c", "function", {"duplicate", ""}});
  check_input_order();
}

TEST(Glm53ChatTemplateTest, RejectsNonObjectTemplateOptions) {
  const Glm53ChatTemplate renderer;
  EXPECT_FALSE(
      renderer.apply({{"user", "text"}}, {}, "clear_thinking").has_value());
}

TEST(Glm53ChatTemplateTest, RejectsMalformedOrNonObjectToolArguments) {
  const Glm53ChatTemplate renderer;
  ChatMessages messages = {{"assistant", ""}};
  for (const char* args : {"{", "[]", "null", "42"}) {
    messages[0].tool_calls =
        Message::ToolCallVec{{"a", "function", {"lookup", args}}};
    EXPECT_FALSE(renderer.apply(messages).has_value()) << args;
  }
}

TEST(Glm53ChatTemplateTest, RendersTextPartsAndCheckpointMediaMarkers) {
  const ChatMessages messages = {
      {"user",
       MMContentVec{{"text", "A"}, {"image_url", ImageURL{}}, {"text", "B"}}},
      {"tool",
       MMContentVec{{"video", VideoURL{}}, {"input_audio", AudioURL{}}}}};
  const Glm53ChatTemplate flash(/*multimodal=*/true);
  EXPECT_EQ(
      flash.apply(messages),
      "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>"
      "A<|begin_of_image|><|image|><|end_of_image|>B<|observation|>"
      "<tool_response><|begin_of_video|><|video|><|end_of_video|>"
      "<|begin_of_audio|><|end_of_audio|></tool_response><|assistant|><think>");
  const Glm53ChatTemplate renderer;
  EXPECT_EQ(
      renderer.apply({messages.front()}),
      "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>A"
      "<reminder>You are unable to process this image because you don't have "
      "multi-modal input ability. Try different "
      "methods.</reminder>B<|assistant|><think>");
}

}  // namespace
}  // namespace xllm

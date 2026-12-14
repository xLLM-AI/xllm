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

#include "framework/chat_template/chat_template.h"

#include <gtest/gtest.h>

#include <future>
#include <string>
#include <utility>

#include "core/framework/chat_template/glm53_chat_template.h"
#include "core/framework/chat_template/rust_chat_template.h"
#include "core/framework/config/model_config.h"
#include "framework/chat_template/chat_template_factory.h"
#include "framework/chat_template/deepseek_v32_cpp_template.h"
#include "framework/chat_template/deepseek_v4_cpp_template.h"
#include "framework/chat_template/jinja_chat_template.h"
#include "framework/tokenizer/tokenizer_args.h"

namespace xllm {
namespace {

class ScopedChatTemplateConfig final {
 public:
  explicit ScopedChatTemplateConfig(bool enabled, bool use_minijinja = false)
      : old_value_(ModelConfig::get_instance().use_cpp_chat_template()),
        old_minijinja_(ModelConfig::get_instance().use_minijinja()) {
    ModelConfig::get_instance().use_minijinja(use_minijinja);
    ModelConfig::get_instance().use_cpp_chat_template(enabled);
  }

  ~ScopedChatTemplateConfig() {
    ModelConfig::get_instance().use_cpp_chat_template(old_value_);
    ModelConfig::get_instance().use_minijinja(old_minijinja_);
  }

 private:
  bool old_value_;
  bool old_minijinja_;
};

TEST(ChatTemplateFactory, DeepseekV32FallsBackToJinjaWhenFlagDisabled) {
  ScopedChatTemplateConfig scoped_flag(/*enabled=*/false);
  TokenizerArgs args;

  std::unique_ptr<ChatTemplate> impl =
      ChatTemplateFactory::create(args, /*model_type=*/"deepseek_v32");

  ASSERT_TRUE(impl != nullptr);
  EXPECT_NE(dynamic_cast<JinjaChatTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV32CppTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV4CppTemplate*>(impl.get()), nullptr);
}

TEST(ChatTemplateFactory, DeepseekV4FallsBackToJinjaWhenFlagDisabled) {
  ScopedChatTemplateConfig scoped_flag(/*enabled=*/false);
  TokenizerArgs args;

  std::unique_ptr<ChatTemplate> impl =
      ChatTemplateFactory::create(args, /*model_type=*/"deepseek_v4");

  ASSERT_TRUE(impl != nullptr);
  EXPECT_NE(dynamic_cast<JinjaChatTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV32CppTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV4CppTemplate*>(impl.get()), nullptr);
}

TEST(ChatTemplateFactory, DeepseekV4UsesCppTemplateWhenFlagEnabled) {
  ScopedChatTemplateConfig scoped_flag(/*enabled=*/true);
  TokenizerArgs args;

  std::unique_ptr<ChatTemplate> impl =
      ChatTemplateFactory::create(args, /*model_type=*/"deepseek_v4");

  ASSERT_TRUE(impl != nullptr);
  EXPECT_EQ(dynamic_cast<JinjaChatTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV32CppTemplate*>(impl.get()), nullptr);
  EXPECT_NE(dynamic_cast<DeepseekV4CppTemplate*>(impl.get()), nullptr);
}

TEST(ChatTemplateFactory, NonDeepseekModelUsesJinjaWhenFlagEnabled) {
  ScopedChatTemplateConfig scoped_flag(/*enabled=*/true);
  TokenizerArgs args;

  ModelConfig::get_instance().use_cpp_chat_template(false);
  std::unique_ptr<ChatTemplate> impl =
      ChatTemplateFactory::create(args, /*model_type=*/"qwen3");

  ASSERT_TRUE(impl != nullptr);
  EXPECT_NE(dynamic_cast<JinjaChatTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV32CppTemplate*>(impl.get()), nullptr);
  EXPECT_EQ(dynamic_cast<DeepseekV4CppTemplate*>(impl.get()), nullptr);
}

TEST(ChatTemplateFactory, Glm53SelectsNativeForTheCheckpointTemplate) {
  ScopedChatTemplateConfig flags(/*enabled=*/true, /*use_minijinja=*/true);
  auto& config = ModelConfig::get_instance();
  config.normalize_cpp_chat_template("glm_moe_dsa");
  TokenizerArgs args;
  args.chat_template(
      "[gMASK]<sop>{% set effective_reasoning_effort = 'high' %}"
      "{% macro is_list_of_outputs(m) %}{% endmacro %}");
  const auto native = ChatTemplateFactory::create(args, "glm_moe_dsa");
  EXPECT_NE(dynamic_cast<Glm53ChatTemplate*>(native.get()), nullptr);
  EXPECT_EQ(native->apply({{"user", "Q"}}),
            "[gMASK]<sop><|system|>Reasoning Effort: "
            "Max<|user|>Q<|assistant|><think>");

  config.use_cpp_chat_template(false);
  const auto fallback = ChatTemplateFactory::create(args, "glm_moe_dsa");
  EXPECT_EQ(fallback->apply({}), "[gMASK]<sop>");
}

TEST(ChatTemplateFactory, EarlierGlmCheckpointsKeepTheirTemplate) {
  for (const bool use_minijinja : {false, true}) {
    ScopedChatTemplateConfig flags(/*enabled=*/true, use_minijinja);
    ModelConfig::get_instance().normalize_cpp_chat_template("glm_moe_dsa");
    TokenizerArgs args;
    args.chat_template(
        "[gMASK]<sop>{% set effective_reasoning_effort = 'high' %}"
        "{{ effective_reasoning_effort }}");
    const auto legacy = ChatTemplateFactory::create(args, "glm_moe_dsa");
    EXPECT_EQ(legacy->apply({{"user", "Q"}}), "[gMASK]<sop>high");
  }
}

TEST(ChatTemplateFactory, Glm53FlashSelectsNativeByModelType) {
  ScopedChatTemplateConfig flags(/*enabled=*/true);
  const ChatMessages messages = {
      {"user", MMContentVec{{"image_url", ImageURL{}}}}};
  for (const char* type : {"glm5_next", "glm5_3_flash", "glm5_next_text"}) {
    ModelConfig::get_instance().normalize_cpp_chat_template(type);
    const auto impl = ChatTemplateFactory::create(TokenizerArgs{}, type);
    EXPECT_EQ(
        impl->apply(messages),
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>"
        "<|begin_of_image|><|image|><|end_of_image|><|assistant|><think>");
  }
}

TEST(ChatTemplateFactory, MiniJinjaRendersGlmToolsAndReasoning) {
  ScopedChatTemplateConfig scoped_flag(/*enabled=*/false,
                                       /*use_minijinja=*/true);
  TokenizerArgs args;
  args.bos_token("[gMASK]<sop>");
  args.chat_template(
      "{{ bos_token }}{{ reasoning_effort | capitalize }}"
      "{% for tool in tools if not tool.function.defer_loading %}"
      "{{ tool.function.parameters | tojson(ensure_ascii=False) }}{% endfor %}"
      "{{ messages[0].reasoning_content.strip() }}"
      "{% for k, v in messages[0].tool_calls[0].function.arguments.items() %}"
      "<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>{% endfor %}"
      "{{ messages[1].tool_call_id }}={{ messages[1].content }}"
      "{% if add_generation_prompt %}{% generation %}<think>{% endgeneration "
      "%}{% endif %}");
  const auto impl = ChatTemplateFactory::create(args, "glm_moe_dsa");
  ASSERT_NE(dynamic_cast<RustChatTemplate*>(impl.get()), nullptr);
  ChatMessages messages = {{"assistant", ""}, {"tool", "晴"}};
  messages[0].reasoning_content = "  plan  ";
  messages[0].tool_calls = Message::ToolCallVec{
      {"id1", "function", {"weather", R"({"z":"北京","a":2})"}}};
  messages[1].tool_call_id = "id1";
  std::vector<JsonTool> tools = {
      {"function",
       JsonFunction("weather", "", {{"z", "天气<&>"}, {"a", true}})},
      {"function", JsonFunction("hidden", "", {{"x", 3}})}};
  tools.back().function.defer_loading = true;
  const auto rendered = impl->apply_with_generation_mode(
      messages, tools, {{"reasoning_effort", "high"}});
  ASSERT_TRUE(rendered.has_value());
  EXPECT_EQ(rendered->prompt.text(),
            R"([gMASK]<sop>High{"z": "天气<&>", "a": true}plan)"
            "<arg_key>z</arg_key><arg_value>北京</arg_value>"
            "<arg_key>a</arg_key><arg_value>2</arg_value>id1=晴<think>");
  EXPECT_EQ(rendered->generation_mode, ChatTemplateGenerationMode::REASONING);
}

TEST(ChatTemplateFactory, OnlyMiniJinjaGuaranteesUtf8ForTheTokenizer) {
  TokenizerArgs args;
  args.chat_template("{{ messages[0].content }}");
  const ChatMessages messages = {{"user", "北京"}};
  for (const bool use_minijinja : {false, true}) {
    ScopedChatTemplateConfig config(/*enabled=*/false, use_minijinja);
    auto renderer = ChatTemplateFactory::create(args, "glm_moe_dsa");
    auto prompt = renderer->render_prompt(messages, {}, {});
    ASSERT_TRUE(prompt.has_value());
    EXPECT_EQ(prompt->text(), "北京");
    EXPECT_EQ(prompt->has_validated_utf8(), use_minijinja);
    std::string text = std::move(*prompt).take_text();
    EXPECT_EQ(text, "北京");
    EXPECT_FALSE(PromptText(std::move(text)).has_validated_utf8());
  }
}

TEST(ChatTemplateFactory, NativeDeepseekTakesPrecedenceOverMiniJinja) {
  ScopedChatTemplateConfig config(/*enabled=*/true, /*use_minijinja=*/true);
  const TokenizerArgs args;
  for (const std::string model_type : {"deepseek_v4", "deepseek_v41"}) {
    auto impl = ChatTemplateFactory::create(args, model_type);
    EXPECT_NE(dynamic_cast<DeepseekV4CppTemplate*>(impl.get()), nullptr);
  }
}

TEST(RustChatTemplate, EmptyToolsAndThinkingFlagsUseRequestDefaults) {
  TokenizerArgs args;
  args.chat_template(
      "{{ tools | length }}:"
      "{% if add_generation_prompt %}"
      "{{ '<think>' if enable_thinking is undefined or enable_thinking else "
      "'</think>' }}"
      "{% endif %}");
  const RustChatTemplate renderer(args);
  const ChatMessages messages = {{"user", ""}};
  EXPECT_EQ(renderer.apply(messages), "0:<think>");
  const auto chat = renderer.apply_with_generation_mode(
      messages, {}, {{"enable_thinking", false}});
  ASSERT_TRUE(chat.has_value());
  EXPECT_EQ(chat->prompt.text(), "0:</think>");
  EXPECT_EQ(chat->generation_mode, ChatTemplateGenerationMode::CHAT);
  EXPECT_EQ(renderer.apply(messages, {}, {{"add_generation_prompt", false}}),
            "0:");
}

TEST(RustChatTemplate,
     StructuredFieldsKeepOrderAndTypesAcrossNestedContainers) {
  TokenizerArgs args;
  args.bos_token("B");
  args.chat_template(
      "{{ bos_token }}{{ messages[0].content }}{{ tools | length }}"
      "{{ options | tojson }}{{ messages[1].tool_calls | tojson }}"
      "{% if messages[0].tool_calls is undefined %}missing{% endif %}");
  const RustChatTemplate renderer(args);
  ChatMessages messages = {{"user", "ok"}, {"assistant", ""}};
  messages[1].tool_calls.emplace();
  const auto kwargs = nlohmann::ordered_json::parse(
      R"({"messages":[],"tools":[{}],"bos_token":"ignored","options":{)"
      R"("z":[null,true,false,-5,1.25,18446744073709551615,[],{}],)"
      R"("tool_calls":[{"function":{"arguments":"literal"}}],"a":"好"}})");
  EXPECT_EQ(
      renderer.apply(messages, {}, kwargs),
      R"(Bok0{"z": [null, true, false, -5, 1.25, 18446744073709551615, [], {}], )"
      R"("tool_calls": [{"function": {"arguments": "literal"}}], "a": "好"}[]missing)");
}

TEST(RustChatTemplate, InvalidUtf8InBorrowedFieldsFailsOnlyThisRequest) {
  TokenizerArgs args;
  args.chat_template("{{ messages[0].content }}{{ suffix }}");
  const RustChatTemplate renderer(args);
  const std::string invalid(1, static_cast<char>(0xff));
  const ChatMessages valid = {{"user", "test"}};
  EXPECT_FALSE(renderer.apply({{"user", invalid}}).has_value());
  EXPECT_FALSE(renderer.apply(valid, {}, {{"suffix", invalid}}).has_value());
  EXPECT_EQ(renderer.apply(valid, {}, {{"suffix", "!"}}), "test!");
}

TEST(RustChatTemplate, ValidatesMultibyteTextAcrossSimdBlocks) {
  TokenizerArgs args;
  args.chat_template("{{ messages[0].content }}");
  const RustChatTemplate renderer(args);

  // Both multibyte characters straddle 64-byte validation blocks.
  const std::string text =
      std::string(63, 'a') + "🌏" + std::string(124, 'b') + "界";
  std::string malformed = text;
  malformed[64] = 'x';
  EXPECT_FALSE(renderer.apply({{"user", malformed}}).has_value());
  const std::string truncated = text.substr(0, text.size() - 1);
  EXPECT_FALSE(renderer.apply({{"user", truncated}}).has_value());
  EXPECT_EQ(renderer.apply({{"user", text}}), text);
}

TEST(RustChatTemplate, RequestFailuresDoNotChangeCompiledTemplate) {
  TokenizerArgs args;
  args.chat_template(
      "{% if fail %}{{ messages[0].content }}{{ raise_exception('invalid') }}"
      "{% endif %}"
      "{% if flag is undefined %}missing{% elif flag is none %}null{% endif %}"
      "{{ messages[0].content }}{% raw %}{% generation %}{% endraw %}");
  const RustChatTemplate renderer(args);
  ChatMessages messages = {{"user", std::string("a\0b", 3)}};
  EXPECT_FALSE(renderer.apply(messages, {}, {{"fail", true}}).has_value());
  EXPECT_FALSE(renderer.apply(messages, {}, nlohmann::ordered_json::array())
                   .has_value());
  messages[0].tool_calls =
      Message::ToolCallVec{{"id", "function", {"tool", "{bad"}}};
  EXPECT_FALSE(renderer.apply(messages).has_value());
  messages[0].tool_calls.reset();
  EXPECT_EQ(renderer.apply(messages, {}, {{"flag", nullptr}}),
            "null" + std::string("a\0b", 3) + "{% generation %}");
  EXPECT_EQ(renderer.apply(messages),
            "missing" + std::string("a\0b", 3) + "{% generation %}");
}

TEST(RustChatTemplate, ConcurrentRendersPreserveMediaOrderAndIsolateKwargs) {
  TokenizerArgs args;
  args.chat_template(
      "{% for item in messages[0].content %}"
      "{{ item.text if item.type == 'text' else item.type }}{% endfor %}"
      "{{ options | tojson(sort_keys=true, separators=(',', ':')) }}");
  const RustChatTemplate renderer(args);
  const ChatMessages messages = {
      {"user",
       MMContentVec{{"text", "A"}, {"image_url", ImageURL{}}, {"text", "B"}}}};
  std::vector<std::future<void>> workers;
  workers.reserve(4);
  for (int32_t i = 0; i < 4; ++i) {
    workers.emplace_back(
        std::async(std::launch::async, [&renderer, &messages, i] {
          const nlohmann::ordered_json kwargs = {
              {"options", {{"z", i}, {"a", true}}}};
          for (int32_t n = 0; n < 16; ++n) {
            EXPECT_EQ(renderer.apply(messages, {}, kwargs),
                      R"(Aimage_urlB{"a":true,"z":)" + std::to_string(i) + "}");
          }
        }));
  }
  for (auto& worker : workers) {
    worker.get();
  }
}

}  // namespace
}  // namespace xllm

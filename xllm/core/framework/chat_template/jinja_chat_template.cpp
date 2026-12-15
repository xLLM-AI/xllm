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

#include "framework/chat_template/jinja_chat_template.h"

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include "core/framework/chat_template/template_inputs.h"

namespace xllm {

namespace {

bool requires_polyfills(const minja::chat_template_caps& caps,
                        const MessageFeatures& features,
                        bool has_tools) {
  // Mirrors minja::chat_template::apply with its default options.
  return !caps.supports_system_role || (has_tools && !caps.supports_tools) ||
         (features.has_tool_calls && !caps.supports_tool_calls) ||
         (features.has_tool_responses && !caps.supports_tool_responses) ||
         (features.has_tool_calls && caps.requires_object_arguments) ||
         (features.has_string_content && caps.requires_typed_content);
}

// The `strftime_now(format)` global minja::chat_template::apply defines for
// every render, bound to the render's wall-clock time.
minja::Value make_strftime_now() {
  const auto now = std::chrono::system_clock::now();
  return minja::Value::callable(
      [now](const std::shared_ptr<minja::Context>& /*context*/,
            minja::ArgumentsValue& args) -> minja::Value {
        args.expectArgs("strftime_now", {1, 1}, {0, 0});
        const std::string format = args.args[0].get<std::string>();
        const std::time_t time = std::chrono::system_clock::to_time_t(now);
        std::tm local_time{};
        CHECK(localtime_r(&time, &local_time) != nullptr);
        std::ostringstream out;
        out << std::put_time(&local_time, format.c_str());
        return minja::Value(out.str());
      });
}

void replace_undefined_tests(std::string& block) {
  char quote = '\0';
  for (size_t pos = 0; pos < block.size(); ++pos) {
    const char current = block[pos];
    if (quote != '\0') {
      if (current == '\\') {
        ++pos;
      } else if (current == quote) {
        quote = '\0';
      }
      continue;
    }
    if (current == '\'' || current == '"') {
      quote = current;
      continue;
    }

    static constexpr char kIsNotUndefined[] = " is not undefined";
    static constexpr char kIsNotNone[] = " is not none";
    static constexpr char kIsUndefined[] = " is undefined";
    static constexpr char kIsNone[] = " is none";
    static constexpr char kGlmOutputTest[] = "m.content.0.output is defined";
    static constexpr char kGlmBracketOutputTest[] =
        "m.content[0].output is defined";
    static constexpr char kGuardedGlmOutputTest[] =
        "(m.content is not string and m.content.0.output is defined)";
    if (block.compare(pos, sizeof(kIsNotUndefined) - 1, kIsNotUndefined) == 0) {
      block.replace(pos, sizeof(kIsNotUndefined) - 1, kIsNotNone);
    } else if (block.compare(pos, sizeof(kIsUndefined) - 1, kIsUndefined) ==
               0) {
      block.replace(pos, sizeof(kIsUndefined) - 1, kIsNone);
    } else if (block.compare(pos, sizeof(kGlmOutputTest) - 1, kGlmOutputTest) ==
               0) {
      block.replace(pos, sizeof(kGlmOutputTest) - 1, kGuardedGlmOutputTest);
      pos += sizeof(kGuardedGlmOutputTest) - 2;
    } else if (block.compare(pos,
                             sizeof(kGlmBracketOutputTest) - 1,
                             kGlmBracketOutputTest) == 0) {
      block.replace(
          pos, sizeof(kGlmBracketOutputTest) - 1, kGuardedGlmOutputTest);
      pos += sizeof(kGuardedGlmOutputTest) - 2;
    }
  }
}

std::string normalize_minja_tests(std::string chat_template) {
  size_t search_pos = 0;
  while (search_pos < chat_template.size()) {
    const size_t expression_pos = chat_template.find("{{", search_pos);
    const size_t statement_pos = chat_template.find("{%", search_pos);
    const size_t block_pos = std::min(expression_pos, statement_pos);
    if (block_pos == std::string::npos) {
      break;
    }

    const std::string close = block_pos == expression_pos ? "}}" : "%}";
    const size_t close_pos = chat_template.find(close, block_pos + 2);
    if (close_pos == std::string::npos) {
      break;
    }

    std::string block =
        chat_template.substr(block_pos, close_pos + close.size() - block_pos);
    // Qwen3.8's official template uses Jinja's `is undefined` test for optional
    // arguments. Minja represents missing arguments as null and only supports
    // `is none`, so normalize the test before Minja parses the template.
    replace_undefined_tests(block);
    chat_template.replace(
        block_pos, close_pos + close.size() - block_pos, block);
    search_pos = block_pos + block.size();
  }
  return chat_template;
}
}  // namespace

JinjaChatTemplate::JinjaChatTemplate(const TokenizerArgs& args) {
  try {
    template_ = std::make_unique<minja::chat_template>(
        normalize_minja_tests(args.chat_template()),
        args.bos_token(),
        args.eos_token());
    // Same parse options minja::chat_template uses for its own root.
    template_root_ = minja::Parser::parse(template_->source(),
                                          {/*trim_blocks=*/true,
                                           /*lstrip_blocks=*/true,
                                           /*keep_trailing_newline=*/false});
    // minja rebuilds its ~30 builtin callables for every render; they are
    // immutable, so build them once and share them across renders.
    builtins_ = minja::Context::builtins();
    LOG(INFO) << "Jinja chat template init succeed.";

  } catch (const std::exception& e) {
    LOG(FATAL) << "Failed to parse jinja chat template, TokenizerArgs: " << args
               << std::endl
               << "Error message: " << e.what();
  }
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages) const {
  const std::vector<xllm::JsonTool> empty_tools;
  const nlohmann::ordered_json chat_template_kwargs;
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  const std::vector<xllm::JsonTool> empty_tools;
  return apply(messages, empty_tools, chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json messages) const {
  // Call the overloaded method with empty tools
  const nlohmann::ordered_json chat_template_kwargs = nlohmann::json::object();
  return apply(std::move(messages),
               nlohmann::ordered_json::array(),
               chat_template_kwargs);
}

std::optional<std::string> JinjaChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<xllm::JsonTool>& json_tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  auto inputs = make_template_inputs(messages, json_tools);
  return apply_impl(
      std::move(inputs.messages),
      std::move(inputs.tools),
      chat_template_kwargs,
      requires_polyfills(
          template_->original_caps(), inputs.features, !json_tools.empty()));
}

std::optional<std::string> JinjaChatTemplate::apply(
    nlohmann::ordered_json messages,
    nlohmann::ordered_json tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  return apply_impl(std::move(messages),
                    std::move(tools),
                    chat_template_kwargs,
                    std::nullopt);
}

std::optional<std::string> JinjaChatTemplate::apply_impl(
    nlohmann::ordered_json messages,
    nlohmann::ordered_json tools,
    const nlohmann::ordered_json& chat_template_kwargs,
    std::optional<bool> polyfills_required) const {
  try {
    const bool use_polyfills = polyfills_required.has_value()
                                   ? *polyfills_required
                                   : needs_polyfills(messages, tools);
    if (!use_polyfills) {
      return render_native(messages, tools, chat_template_kwargs);
    }

    // The template cannot take these inputs as they are; let minja rewrite
    // them into a shape it does support.
    minja::chat_template_inputs input;
    // The documents were built for this call alone; moving them in spares a
    // deep copy of every message body on the request path.
    input.messages = std::move(messages);
    input.tools = std::move(tools);
    input.add_generation_prompt = true;
    input.extra_context = chat_template_kwargs;
    minja::chat_template_options options;

    return template_->apply(input, options);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to apply chat template: " << e.what();
    return std::nullopt;
  }
}

bool JinjaChatTemplate::needs_polyfills(
    const nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools) const {
  const bool has_tools = tools.is_array() && !tools.empty();
  MessageFeatures features;
  for (const auto& message : messages) {
    if (const auto it = message.find("tool_calls");
        it != message.end() && !it->is_null()) {
      features.has_tool_calls = true;
    }
    if (const auto it = message.find("role");
        it != message.end() && *it == "tool") {
      features.has_tool_responses = true;
    }
    if (const auto it = message.find("content");
        it != message.end() && it->is_string()) {
      features.has_string_content = true;
    }
  }
  return requires_polyfills(template_->original_caps(), features, has_tools);
}

std::string JinjaChatTemplate::render_native(
    const nlohmann::ordered_json& messages,
    const nlohmann::ordered_json& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  // The context minja::chat_template::apply assembles on its no-polyfill path,
  // minus its copies of the message list, on the shared builtin globals.
  minja::Value root = minja::Value::object();
  root.set("messages", minja::Value(messages));
  root.set("add_generation_prompt", minja::Value(true));
  auto context = minja::Context::make(std::move(root), builtins_);
  context->set("bos_token", minja::Value(template_->bos_token()));
  context->set("eos_token", minja::Value(template_->eos_token()));
  context->set("strftime_now", make_strftime_now());
  if (!tools.is_null()) {
    context->set("tools", minja::Value(tools));
  }
  if (!chat_template_kwargs.is_null()) {
    for (const auto& [key, value] : chat_template_kwargs.items()) {
      context->set(key, minja::Value(value));
    }
  }
  return template_root_->render(context);
}

}  // namespace xllm

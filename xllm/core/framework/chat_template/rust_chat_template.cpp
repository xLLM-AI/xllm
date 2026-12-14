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

#include "core/framework/chat_template/rust_chat_template.h"

#include <utility>

#include "core/framework/chat_template/template_inputs.h"
#include "core/framework/tokenizer/tokenizer_args.h"

namespace xllm {

RustChatTemplate::RustChatTemplate(const TokenizerArgs& args)
    : use_modality_as_content_type_(args.use_modality_as_content_type()),
      renderer_(args.chat_template(),
                args.bos_token(),
                args.eos_token(),
                args.pad_token()) {}

std::optional<std::string> RustChatTemplate::apply(
    const ChatMessages& messages) const {
  return apply(messages, {}, {});
}

std::optional<std::string> RustChatTemplate::apply(
    const ChatMessages& messages,
    const std::vector<JsonTool>& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  auto prompt = render_prompt(messages, tools, chat_template_kwargs);
  if (!prompt) {
    return std::nullopt;
  }
  return std::move(*prompt).take_text();
}

std::optional<PromptText> RustChatTemplate::render_prompt(
    const ChatMessages& messages,
    const std::vector<JsonTool>& tools,
    const nlohmann::ordered_json& chat_template_kwargs) const {
  MiniJinjaInputs inputs;
  inputs.project(messages, tools, [&](const MMContent& part) {
    project_media_part(part.type,
                       use_modality_as_content_type_,
                       [&](std::string_view key, std::string_view value) {
                         inputs.string(key, value);
                       });
  });
  std::optional<PromptText> prompt(
      renderer_.render(std::move(inputs), chat_template_kwargs));
  if (prompt) {
    // The writer appends MiniJinja's UTF-8 output verbatim.
    prompt->validated_utf8_ = true;
  }
  return prompt;
}

}  // namespace xllm

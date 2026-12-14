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

#pragma once

#include <memory>
#include <minja/chat-template.hpp>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "core/common/message.h"
#include "core/common/types.h"
#include "framework/chat_template/chat_template.h"
#include "framework/tokenizer/tokenizer_args.h"

namespace xllm {

// A chat template implementation that uses jinja2 as the template engine.
class JinjaChatTemplate : public ChatTemplate {
 public:
  explicit JinjaChatTemplate(const TokenizerArgs& args);

  std::optional<std::string> apply(const ChatMessages& messages) const override;

  std::optional<std::string> apply(
      const ChatMessages& messages,
      const std::vector<xllm::JsonTool>& json_tools,
      const nlohmann::ordered_json& chat_template_kwargs) const override;

 protected:
  // Renders already-converted JSON documents. `messages` and `tools` are sinks:
  // they are handed to the template engine by move, so callers that own them
  // should std::move them in to avoid a deep copy of the conversation.
  std::optional<std::string> apply(nlohmann::ordered_json messages) const;

  std::optional<std::string> apply(
      nlohmann::ordered_json messages,
      nlohmann::ordered_json tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

  std::optional<std::string> apply(
      const ChatMessages& messages,
      const nlohmann::ordered_json& chat_template_kwargs) const;

  // Whether minja::chat_template::apply would rewrite these inputs before
  // rendering (system-role, tools, tool-call, tool-response, object-argument
  // or typed-content polyfills), given what the template natively supports.
  bool needs_polyfills(const nlohmann::ordered_json& messages,
                       const nlohmann::ordered_json& tools) const;

 private:
  // Typed inputs provide their conversion-time decision; JSON inputs use
  // nullopt to request capability scanning inside the render error boundary.
  std::optional<std::string> apply_impl(
      nlohmann::ordered_json messages,
      nlohmann::ordered_json tools,
      const nlohmann::ordered_json& chat_template_kwargs,
      std::optional<bool> polyfills_required) const;

  // Renders inputs the template supports natively. Builds the same context
  // minja::chat_template::apply does, but on top of the builtin globals
  // constructed once in the constructor instead of on every render.
  std::string render_native(
      const nlohmann::ordered_json& messages,
      const nlohmann::ordered_json& tools,
      const nlohmann::ordered_json& chat_template_kwargs) const;

  const bool use_modality_as_content_type_;
  std::unique_ptr<minja::chat_template> template_;
  // The parsed template and the builtin globals it renders against; both are
  // read-only after construction and shared by every render.
  std::shared_ptr<minja::TemplateNode> template_root_;
  std::shared_ptr<minja::Context> builtins_;
};

}  // namespace xllm

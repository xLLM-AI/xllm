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

#pragma once

#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "core/framework/chat_template/rust/renderer.h"

namespace xllm {

// One synchronous render owns the descriptors. All strings and JSON keys
// borrow storage from the request, model, or string literals.
class MiniJinjaInputs final {
 public:
  void string(std::string_view key, std::string_view text);
  void json(std::string_view key, const nlohmann::ordered_json& value) {
    add_json(key, value, {});
  }
  void media(std::string_view type);
  void json_messages(const nlohmann::ordered_json& messages);

  template <typename Message, typename Tool, typename AddPart>
  void project(const std::vector<Message>& messages,
               const std::vector<Tool>& tools,
               AddPart add_part) {
    fields_.reserve(8 + messages.size() * 4 + tools.size() * 6);
    objects("messages", messages, [&](const Message& message) {
      string("role", message.role);
      if (const auto* text = std::get_if<std::string>(&message.content)) {
        string("content", *text);
      } else {
        objects("content", std::get<1>(message.content), [&](const auto& part) {
          if (part.type == "text") {
            string("type", part.type);
            string("text", part.text);
          } else {
            add_part(part);
          }
        });
      }
      // Preserve the field order of each API for templates that iterate
      // message keys or serialize a whole message with tojson.
      if constexpr (requires { message.tool_call_id.has_value(); }) {
        if (message.tool_call_id) {
          string("tool_call_id", *message.tool_call_id);
        }
        reasoning(message.reasoning_content);
        tool_calls(message.tool_calls, RustChatKind::Arguments);
      } else {
        // Service must be able to replay a conversation even when an
        // earlier assistant turn contains malformed function arguments.
        tool_calls(message.tool_calls,
                   message.role == "assistant" ? RustChatKind::HistoryArguments
                                               : RustChatKind::Arguments);
        reasoning(message.reasoning_content);
        if (!message.tool_call_id.empty()) {
          string("tool_call_id", message.tool_call_id);
        }
      }
    });

    objects("tools", tools, [&](const Tool& tool) {
      string("type", tool.type);
      object("function", [&] {
        string("name", tool.function.name);
        string("description", tool.function.description);
        json("parameters", tool.function.parameters);
        if constexpr (requires { tool.function.defer_loading; }) {
          if (tool.function.defer_loading) {
            boolean("defer_loading", *tool.function.defer_loading);
          }
        }
      });
    });
  }

 private:
  friend class MiniJinjaRenderer;
  static RustChatString view(std::string_view text) {
    return {text.data(), text.size()};
  }
  void reasoning(const std::optional<std::string>& content) {
    if (content) {
      string("reasoning_content", *content);
    }
  }

  template <typename Calls>
  void tool_calls(const std::optional<Calls>& calls,
                  RustChatKind argument_kind) {
    if (!calls) {
      return;
    }
    objects("tool_calls", *calls, [&](const auto& call) {
      string("id", call.id);
      string("type", call.type);
      object("function", [&] {
        string("name", call.function.name);
        arguments(call.function.arguments, argument_kind);
      });
    });
  }

  void arguments(std::string_view text, RustChatKind kind);
  void history_arguments(const nlohmann::ordered_json& value);
  void boolean(std::string_view key, bool value);
  void add_json(std::string_view key,
                const nlohmann::ordered_json& value,
                std::span<const std::string_view> argument_path);

  template <typename Fill>
  void container(std::string_view key, RustChatKind kind, Fill fill) {
    const size_t index = fields_.size();
    fields_.push_back({view(key), {kind, {.descendants = 0}}});
    fill();
    fields_[index].value.descendants = fields_.size() - index - 1;
  }

  template <typename Fill>
  void array(std::string_view key, Fill fill) {
    container(key, RustChatKind::Array, fill);
  }

  template <typename Fill>
  void object(std::string_view key, Fill fill) {
    container(key, RustChatKind::Object, fill);
  }

  template <typename T, typename Fill>
  void objects(std::string_view key, const std::vector<T>& values, Fill fill) {
    array(key, [&] {
      for (const auto& value : values) {
        object("", [&] { fill(value); });
      }
    });
  }

  std::vector<RustChatField> fields_;
};

// Shared by the engine and the standalone routing service.
class MiniJinjaRenderer final {
 public:
  MiniJinjaRenderer(const std::string& source,
                    std::string bos_token,
                    std::string eos_token,
                    std::string pad_token);

  std::optional<std::string> render(MiniJinjaInputs inputs,
                                    const nlohmann::ordered_json& kwargs) const;

 private:
  std::unique_ptr<RustChatRenderer, decltype(&rust_chat_renderer_free)>
      renderer_{nullptr, rust_chat_renderer_free};
  std::string bos_token_;
  std::string eos_token_;
  std::string pad_token_;
};

}  // namespace xllm

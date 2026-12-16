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

#include "core/framework/chat_template/minijinja_renderer.h"

#include <glog/logging.h>

#include <exception>
#include <nlohmann/json.hpp>
#include <utility>

#include "core/util/scope_guard.h"

extern "C" void rust_chat_warn_invalid_arguments(size_t len) noexcept {
  LOG(WARNING) << "Invalid historical tool arguments (" << len
               << " bytes), rendering an empty object";
}

namespace xllm {
namespace {

bool append_prompt(void* context, const char* data, size_t len) noexcept {
  // Report allocation or length failures to MiniJinja across the C ABI.
  try {
    auto& prompt = *static_cast<std::string*>(context);
    // Leave room for role and generation markers so a short suffix does
    // not double the capacity immediately after a long message.
    constexpr size_t kSuffixReserve = 128;
    if (len > kSuffixReserve && len > prompt.capacity()) {
      prompt.reserve(prompt.size() + len + kSuffixReserve);
    }
    prompt.append(data, len);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

std::string take_buffer(RustChatBuffer buffer) {
  const ScopeGuard release([buffer] { rust_chat_buffer_free(buffer); });
  return std::string(buffer.data, buffer.len);
}

}  // namespace

MiniJinjaRenderer::MiniJinjaRenderer(const std::string& source,
                                     std::string bos_token,
                                     std::string eos_token,
                                     std::string pad_token)
    : bos_token_(std::move(bos_token)),
      eos_token_(std::move(eos_token)),
      pad_token_(std::move(pad_token)) {
  // Completion and embedding models can start without a chat template.
  if (source.empty()) {
    return;
  }
  RustChatBuffer error{};
  renderer_.reset(rust_chat_compile(source.data(), source.size(), &error));
  CHECK(renderer_) << "Failed to compile MiniJinja chat template: "
                   << take_buffer(error);
}

void MiniJinjaInputs::string(std::string_view key, std::string_view text) {
  fields_.push_back({view(key), {RustChatKind::String, {.text = view(text)}}});
}

void MiniJinjaInputs::media(std::string_view type) {
  // Templates may check the modality in "type" or look up the original API key.
  const std::string_view modality = type.substr(0, type.find('_'));
  if ((modality == "image" || modality == "video" || modality == "audio") &&
      (type.ends_with("_url") || type.ends_with("_embedding"))) {
    string("type", modality);
    string(modality, "mm place holder");
  } else {
    string("type", type);
  }
  string(type, "mm place holder");
}

void MiniJinjaInputs::boolean(std::string_view key, bool value) {
  fields_.push_back({view(key), {RustChatKind::Bool, {.boolean = value}}});
}

void MiniJinjaInputs::arguments(std::string_view text, RustChatKind kind) {
  fields_.push_back({view("arguments"), {kind, {.text = view(text)}}});
}

void MiniJinjaInputs::json_messages(const nlohmann::ordered_json& messages) {
  // The service also exposes an already projected JSON input. Interpret
  // arguments only at the OpenAI tool call path, never in arbitrary schemas.
  static constexpr std::string_view kArgumentPath[] = {
      "tool_calls", "function", "arguments"};
  array("messages", [&] {
    for (const auto& message : messages) {
      const auto role = message.find("role");
      if (role != message.end() && *role == "assistant") {
        add_json("", message, kArgumentPath);
      } else {
        json("", message);
      }
    }
  });
}

// Schemas and template kwargs are already dynamic values. Walk them in place
// to retain key order, integer widths, and the distinction between null and
// absent.
void MiniJinjaInputs::add_json(
    std::string_view key,
    const nlohmann::ordered_json& value,
    std::span<const std::string_view> argument_path) {
  using Type = nlohmann::ordered_json::value_t;
  switch (value.type()) {
    case Type::object:
      object(key, [&] {
        for (const auto& [name, member] : value.items()) {
          if (argument_path.empty() || argument_path.front() != name) {
            json(name, member);
          } else if (argument_path.size() > 1) {
            add_json(name, member, argument_path.subspan(1));
          } else {
            history_arguments(member);
          }
        }
        if (argument_path.size() == 1 && !value.contains("arguments")) {
          object("arguments", [] {});
        }
      });
      break;
    case Type::array:
      array(key, [&] {
        for (const auto& item : value) {
          add_json("", item, argument_path);
        }
      });
      break;
    case Type::string:
      string(key, value.get_ref<const std::string&>());
      break;
    case Type::boolean:
      boolean(key, value.get<bool>());
      break;
    case Type::number_integer:
      fields_.push_back(
          {view(key),
           {RustChatKind::Signed, {.signed_number = value.get<int64_t>()}}});
      break;
    case Type::number_unsigned:
      fields_.push_back({view(key),
                         {RustChatKind::Unsigned,
                          {.unsigned_number = value.get<uint64_t>()}}});
      break;
    case Type::number_float:
      fields_.push_back(
          {view(key), {RustChatKind::Float, {.number = value.get<double>()}}});
      break;
    default:
      fields_.push_back({view(key), {RustChatKind::Null, {}}});
      break;
  }
}

void MiniJinjaInputs::history_arguments(const nlohmann::ordered_json& value) {
  if (value.is_string()) {
    arguments(value.get_ref<const std::string&>(),
              RustChatKind::HistoryArguments);
  } else if (value.is_object()) {
    json("arguments", value);
  } else {
    LOG_IF(WARNING, !value.is_null())
        << "Historical tool arguments have type " << value.type_name()
        << ", rendering an empty object";
    object("arguments", [] {});
  }
}

std::optional<std::string> MiniJinjaRenderer::render(
    MiniJinjaInputs inputs,
    const nlohmann::ordered_json& kwargs) const {
  if (!renderer_) {
    LOG(ERROR) << "MiniJinja requires a model chat template";
    return std::nullopt;
  }
  if (!kwargs.is_null() && !kwargs.is_object()) {
    LOG(ERROR) << "chat_template_kwargs must be a JSON object";
    return std::nullopt;
  }

  for (const auto& [key, value] : kwargs.items()) {
    if (key != "messages" && key != "tools" && key != "bos_token" &&
        key != "eos_token" && key != "pad_token") {
      inputs.json(key, value);
    }
  }
  if (!kwargs.contains("add_generation_prompt")) {
    inputs.boolean("add_generation_prompt", true);
  }
  inputs.string("bos_token", bos_token_);
  inputs.string("eos_token", eos_token_);
  inputs.string("pad_token", pad_token_);

  std::string prompt;
  RustChatBuffer error{};
  if (!rust_chat_render_to(renderer_.get(),
                           inputs.fields_.data(),
                           inputs.fields_.size(),
                           {&prompt, append_prompt},
                           &error)) {
    LOG(ERROR) << "Failed to render MiniJinja chat template: "
               << take_buffer(error);
    return std::nullopt;
  }
  return prompt;
}

}  // namespace xllm

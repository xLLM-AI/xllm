/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/model_loader/hf_model_config.h"

#include <glog/logging.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/util/json_reader.h"
#include "core/util/utils.h"
#include "models/model_registry.h"

namespace xllm {

namespace {

std::string checkpoint_model_type(const JsonReader& reader) {
  std::optional<std::string> model_type =
      reader.value<std::string>("model_type");
  if (!model_type.has_value()) {
    // Speculators-format draft configs nest model_type under
    // transformer_layer_config.
    model_type =
        reader.value<std::string>("transformer_layer_config.model_type");
  }
  if (!model_type.has_value()) {
    return {};
  }

  // MiniMax exports both checkpoints as minimax_m3_vl. Resolve the
  // architecture before selecting the model args loader.
  if (*model_type == "minimax_m3_vl") {
    const auto architectures =
        reader.value<std::vector<std::string>>("architectures");
    if (architectures &&
        std::ranges::find(*architectures,
                          /*value=*/"DSparkMiniMaxDraftModel") !=
            architectures->end()) {
      return "minimax_m3_dspark";
    }
  }

  return *model_type;
}

std::string text_model_type(const JsonReader& reader,
                            const std::string& model_type) {
  const bool is_qwen35_root_type =
      model_type == "qwen3_5" || model_type == "qwen3_5_moe";
  if (!is_qwen35_root_type) {
    return model_type;
  }

  const std::optional<std::string> nested_type =
      reader.value<std::string>("text_config.model_type");
  if (nested_type.has_value()) {
    return *nested_type;
  }

  if (model_type == "qwen3_5_moe") {
    return "qwen3_5_moe_text";
  }
  return "qwen3_5_text";
}

}  // namespace

std::string get_model_type(const JsonReader& reader,
                           const std::filesystem::path& model_path,
                           bool multimodal) {
  const std::string model_type = checkpoint_model_type(reader);
  CHECK(!model_type.empty())
      << "Missing model_type in " << model_path / "config.json";
  return multimodal ? model_type : text_model_type(reader, model_type);
}

std::string get_model_type(const std::filesystem::path& model_path,
                           bool multimodal) {
  JsonReader reader;
  const std::filesystem::path config_json_path = model_path / "config.json";
  if (!std::filesystem::exists(config_json_path)) {
    LOG(FATAL) << "Missing config.json in model path: " << model_path;
  }
  if (!reader.parse(config_json_path.string())) {
    LOG(FATAL) << "Failed to parse config.json file in model path: "
               << model_path;
  }

  return get_model_type(reader, model_path, multimodal);
}

ResolvedModel resolve_checkpoint_model(const std::filesystem::path& model_path,
                                       bool language_model_only,
                                       const std::string& extension_impl,
                                       const std::string& model_impl) {
  JsonReader reader;
  if (!reader.parse((model_path / "config.json").string())) {
    return {};
  }
  std::string model_type = checkpoint_model_type(reader);
  const std::string name = canonical_model_registration_name(model_type);
  // These families share a model type across text and vision checkpoints.
  // Dedicated image models such as DeepSeek-OCR can omit vision_config.
  const bool optional_vision = name == "qwen3_5" || name == "qwen3_5_moe" ||
                               name == "glm5_next" || name == "deepseek_v41" ||
                               name == "minimax_m3_vl";
  const auto* vision = reader.resolve("vision_config");
  if (!language_model_only &&
      (!optional_vision || (vision && vision->is_object())) &&
      ModelRegistry::get_multimodal_processor_factory(
          name, extension_impl, model_impl)) {
    return {std::move(model_type), /*multimodal=*/true};
  }
  return {text_model_type(reader, model_type), /*multimodal=*/false};
}

}  // namespace xllm

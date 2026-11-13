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
#include <string_view>
#include <vector>

#include "core/framework/model/model_type.h"
#include "core/util/json_reader.h"
#include "core/util/utils.h"
#include "models/model_registry.h"

namespace xllm {

ModelLoadMode model_load_mode(std::string_view backend) {
  return backend == "vlm" ? ModelLoadMode::ALLOW_MULTIMODAL
                          : ModelLoadMode::TEXT_ONLY;
}

bool supports_multimodal(const std::string& model_type,
                         ModelLoadMode mode,
                         const std::string& extension_impl) {
  return mode == ModelLoadMode::ALLOW_MULTIMODAL &&
         ModelRegistry::get_multimodal_processor_factory(
             canonical_model_registration_name(model_type), extension_impl) !=
             nullptr;
}

std::string get_model_type(const JsonReader& reader,
                           const std::filesystem::path& model_path,
                           ModelLoadMode mode) {
  std::optional<std::string> model_type =
      reader.value<std::string>("model_type");
  if (!model_type.has_value()) {
    // Speculators-format draft configs nest model_type under
    // transformer_layer_config.
    model_type =
        reader.value<std::string>("transformer_layer_config.model_type");
  }
  if (!model_type.has_value()) {
    LOG(FATAL) << "Missing model_type in " << model_path / "config.json";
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

  const bool is_qwen35_native_model_type =
      *model_type == "qwen3_5" || *model_type == "qwen3_5_moe";
  if (!is_qwen35_native_model_type || mode == ModelLoadMode::ALLOW_MULTIMODAL) {
    return *model_type;
  }

  const std::optional<std::string> text_model_type =
      reader.value<std::string>("text_config.model_type");
  if (text_model_type.has_value()) {
    return *text_model_type;
  }

  if (*model_type == "qwen3_5_moe") {
    return "qwen3_5_moe_text";
  }
  return "qwen3_5_text";
}

std::string get_model_type(const std::filesystem::path& model_path,
                           std::string_view backend) {
  JsonReader reader;
  const std::filesystem::path model_index_path =
      model_path / "model_index.json";
  if (std::filesystem::exists(model_index_path)) {
    if (reader.parse(model_index_path.string())) {
      if (auto value = reader.value<std::string>("_class_name")) {
        return value.value();
      }
    }
  }

  const std::filesystem::path config_json_path = model_path / "config.json";
  if (!std::filesystem::exists(config_json_path)) {
    LOG(FATAL) << "Please check config.json or model_index.json file, one of "
                  "them should exist in the model path: "
               << model_path;
  }
  if (!reader.parse(config_json_path.string())) {
    LOG(FATAL) << "Failed to parse config.json file in model path: "
               << model_path;
  }

  return get_model_type(reader, model_path, model_load_mode(backend));
}

std::string get_model_backend(const std::filesystem::path& model_path,
                              const std::string& extension_impl) {
  JsonReader reader;
  const std::filesystem::path model_index_json_path =
      model_path / "model_index.json";

  if (std::filesystem::exists(model_index_json_path)) {
    reader.parse(model_index_json_path);
    if (reader.value<std::string>("_diffusers_version").has_value()) {
      return "dit";
    }
    LOG(FATAL) << "Please check model_index.json file in model path: "
               << model_path << ", it should contain _diffusers_version key.";
  }

  return ModelRegistry::get_model_backend(get_model_type(model_path),
                                          extension_impl);
}

bool should_enable_mla(std::string_view model_type, std::string_view backend) {
  return backend != "dit" && is_mla_model_type(model_type);
}

}  // namespace xllm

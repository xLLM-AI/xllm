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

#pragma once

#include <filesystem>
#include <string>

namespace xllm {

class JsonReader;

std::string get_model_type(const JsonReader& reader,
                           const std::filesystem::path& model_path,
                           bool multimodal = false);

std::string get_model_type(const std::filesystem::path& model_path,
                           bool multimodal = false);

struct ResolvedModel {
  std::string model_type;
  bool multimodal = false;
};

ResolvedModel resolve_checkpoint_model(const std::filesystem::path& model_path,
                                       bool language_model_only,
                                       const std::string& extension_impl = {},
                                       const std::string& model_impl = {});

}  // namespace xllm

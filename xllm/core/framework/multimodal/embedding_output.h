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

#include <torch/types.h>

#include <cstdint>
#include <string>
#include <unordered_map>

namespace xllm {

enum class EmbeddingOutputLayout : int8_t {
  PER_SEQUENCE = 0,
  PER_ITEM = 1,
};

using EmbeddingOutputMetadata = std::unordered_map<std::string, torch::Tensor>;

struct EmbeddingOutput {
  torch::Tensor embedding;
  EmbeddingOutputMetadata metadata;
  std::string hash_key;
};

}  // namespace xllm

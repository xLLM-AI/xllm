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
#include <span>
#include <vector>

namespace xllm {
class CacheTableLayout;
class ModelParams;
struct DSACacheInfo;
struct DSAGroupInfo;

namespace layer {

class AttentionMetadata;

class DSAMetadataBuilder {
 public:
  static void build_cache_info(
      std::span<const int32_t> layer_ratios,
      const CacheTableLayout& cache_tables,
      int32_t block_size,
      std::vector<std::vector<DSACacheInfo>>& caches_info,
      std::vector<DSAGroupInfo>& group_infos);

  static AttentionMetadata build(
      const ModelParams& params,
      torch::Tensor positions,
      const std::vector<std::vector<DSACacheInfo>>& caches_info,
      const std::vector<DSAGroupInfo>& group_infos);
};

}  // namespace layer
}  // namespace xllm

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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/kv_cache/layout/cache_layout_types.h"

namespace xllm {

// Local to a registry model ID. Target and draft may use the same ordinals.
struct VmmKVPartition {
  CacheNamespace cache_namespace = CacheNamespace::MAIN;
  uint32_t ordinal = 0;

  friend bool operator==(const VmmKVPartition&,
                         const VmmKVPartition&) = default;
};

struct VmmKVPartitionBlocks {
  VmmKVPartition partition;
  std::vector<int32_t> block_ids;

  friend bool operator==(const VmmKVPartitionBlocks&,
                         const VmmKVPartitionBlocks&) = default;
};

using VmmKVBlocks = std::vector<VmmKVPartitionBlocks>;

// One DP group shares logical IDs, but workers can own different tensors.
struct VmmKVBlockMapping {
  VmmKVBlocks blocks;
  std::vector<size_t> pages_per_worker;
};

// A growth plan holds only missing IDs. A suspend/resume snapshot holds
// every live ID and its original worker charges. Fixed logical pages keep
// their common expansion factor.
struct KVCacheMappingPlan {
  size_t physical_pages_per_virtual_page = 0;
  std::vector<std::vector<int64_t>> dp_group_page_ids;
  std::vector<VmmKVBlockMapping> dp_group_blocks;
};

}  // namespace xllm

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

#include "core/kv_cache/block/block_manager.h"

#include <algorithm>

namespace xllm {

std::vector<Block> BlockManager::allocate_prefetch_blocks(
    size_t max_blocks,
    const void* placement_hint) {
  const size_t available =
      std::min(max_blocks, num_free_blocks() + num_blocks_in_prefix_cache());
  auto blocks = allocate(available, placement_hint);
  if (blocks.empty() && available > 0) {
    // Eviction may have freed only a subset of the requested pages.
    return allocate(std::min(max_blocks, num_free_blocks()), placement_hint);
  }
  return blocks;
}

CacheBlockCapacity BlockManager::capacity_snapshot() const {
  return {.configured_blocks = num_total_blocks(),
          .free_blocks = num_free_blocks(),
          .used_blocks = num_used_blocks(),
          .prefix_cached_blocks = num_blocks_in_prefix_cache(),
          .admission_blocks = admission_capacity()};
}

}  // namespace xllm

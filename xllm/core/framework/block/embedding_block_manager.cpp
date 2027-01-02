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

#include "core/framework/block/embedding_block_manager.h"

namespace xllm {

EmbeddingBlockManager::EmbeddingBlockManager(uint32_t num_blocks,
                                             bool track_releases)
    : BlockManagerImpl([num_blocks] {
        Options options;
        options.num_blocks(num_blocks)
            .block_size(/*value=*/1)
            .enable_prefix_cache(/*value=*/false)
            .block_type(/*value=*/BlockType::EMBEDDING)
            .cache_retention(/*value=*/CacheRetention::SEQUENCE);
        return options;
      }()),
      pending_release_(track_releases ? num_blocks : 0) {}

void EmbeddingBlockManager::free(int32_t block_id) {
  if (!pending_release_.empty()) {
    std::lock_guard lock(mutex_);
    if (!pending_release_[block_id]) {
      released_ids_.push_back(block_id);
      pending_release_[block_id] = true;
    }
  }
  BlockManagerImpl::free(block_id);
}

std::vector<int32_t> EmbeddingBlockManager::take_released_ids() {
  std::lock_guard lock(mutex_);
  std::vector<int32_t> ids;
  ids.swap(released_ids_);
  for (const auto id : ids) {
    pending_release_[id] = false;
  }
  return ids;
}

}  // namespace xllm

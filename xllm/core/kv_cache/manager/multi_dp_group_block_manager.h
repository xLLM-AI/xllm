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

#include <atomic>
#include <memory>
#include <vector>

#include "core/kv_cache/block/composite_block_manager.h"

namespace xllm {

class EmbeddingBlockManager;
class VmmKVPageAllocator;

// One device block address space per DP group; TP workers use the same IDs.
class MultiDPGroupBlockManager final {
 public:
  MultiDPGroupBlockManager(int32_t dp_size,
                           BlockManager::Options block_options,
                           uint32_t num_embedding_blocks,
                           VmmKVPageAllocator* page_allocator,
                           bool track_releases = true);
  size_t size() const { return block_managers_.size(); }
  CompositeBlockManager& at(size_t rank) { return *block_managers_.at(rank); }
  const CompositeBlockManager& at(size_t rank) const {
    return *block_managers_.at(rank);
  }
  std::vector<int32_t> take_released_embedding_ids(size_t rank);
  int32_t select_rank() const;
  int32_t assign_rank(Sequence* sequence) const;

 private:
  std::vector<std::unique_ptr<CompositeBlockManager>> block_managers_;
  std::vector<EmbeddingBlockManager*> embedding_managers_;
  mutable std::atomic<size_t> dp_selection_cursor_{0};
};

}  // namespace xllm

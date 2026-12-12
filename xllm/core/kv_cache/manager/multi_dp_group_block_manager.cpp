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

#include "core/kv_cache/manager/multi_dp_group_block_manager.h"

#include "core/framework/block/embedding_block_manager.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/concurrent_block_manager_impl.h"

namespace xllm {

MultiDPGroupBlockManager::MultiDPGroupBlockManager(
    int32_t dp_size,
    BlockManager::Options block_options,
    uint32_t num_embedding_blocks,
    VmmKVPageAllocator* page_allocator,
    bool track_releases) {
  block_managers_.reserve(dp_size);
  for (int32_t i = 0; i < dp_size; ++i) {
    if (block_options.event_journal()) {
      block_options.event_scope(
          KVCacheEventScope{block_options.model_id(), i, "gpu"});
    }
    auto leaves = build_composite_partitions(
        block_options, /*dp_rank=*/i, page_allocator);
    if (block_options.num_speculative_tokens() > 0) {
      // PD admission, cache-store prefill and offload callbacks can run
      // outside the scheduler thread.
      auto embedding = std::make_unique<EmbeddingBlockManager>(
          num_embedding_blocks, track_releases);
      embedding_managers_.push_back(embedding.get());
      std::unique_ptr<BlockManager> embedding_leaf = std::move(embedding);
      if (block_options.enable_disagg_pd() ||
          block_options.enable_kvcache_store() ||
          block_options.enable_host_offload()) {
        embedding_leaf = std::make_unique<ConcurrentBlockManagerImpl>(
            std::move(embedding_leaf));
      }
      const CachePartitionId embedding_id = embedding_leaf->partition_id();
      leaves.emplace(
          embedding_id,
          CompositeBlockManager::LeafEntry{std::move(embedding_leaf),
                                           /*participates_in_admission=*/false,
                                           BlockType::EMBEDDING});
    }
    block_managers_.emplace_back(std::make_unique<CompositeBlockManager>(
        std::move(leaves), block_options));
  }
}

std::vector<int32_t> MultiDPGroupBlockManager::take_released_embedding_ids(
    size_t rank) {
  if (embedding_managers_.empty()) {
    return {};
  }
  return embedding_managers_.at(rank)->take_released_ids();
}

int32_t MultiDPGroupBlockManager::select_rank() const {
  const size_t num_dp_ranks = block_managers_.size();
  if (num_dp_ranks <= 1) {
    return 0;
  }

  // Prefix-cache entries consume physical free blocks but remain evictable.
  // Rank by admissible headroom so an idle prefix cache remains evictable and
  // an empty virtual arena without live physical headroom is not preferred.
  size_t max_available = 0;
  std::vector<size_t> candidate_indices;
  candidate_indices.reserve(num_dp_ranks);
  for (size_t i = 0; i < num_dp_ranks; ++i) {
    const size_t total_blocks = block_managers_[i]->admission_capacity();
    const size_t used_blocks = block_managers_[i]->num_used_blocks();
    // Capacity and usage are advisory snapshots from separate calls. A
    // concurrent allocation can consume headroom between the two reads.
    const size_t available_blocks =
        total_blocks > used_blocks ? total_blocks - used_blocks : 0;
    if (available_blocks > max_available) {
      max_available = available_blocks;
      candidate_indices.clear();
      candidate_indices.emplace_back(i);
    } else if (available_blocks == max_available) {
      candidate_indices.emplace_back(i);
    }
  }

  if (candidate_indices.size() == 1) {
    return static_cast<int32_t>(candidate_indices.front());
  }
  // A fixed first-match tie break concentrates requests on DP 0 when every
  // group's physical pool is full. Rotate equal candidates to spread admission.
  const size_t candidate_offset =
      dp_selection_cursor_.fetch_add(1, std::memory_order_relaxed) %
      candidate_indices.size();
  return static_cast<int32_t>(candidate_indices[candidate_offset]);
}

int32_t MultiDPGroupBlockManager::assign_rank(Sequence* sequence) const {
  int32_t dp_rank = sequence->dp_rank();
  if (dp_rank < 0) {
    dp_rank = select_rank();
    sequence->set_dp_rank(dp_rank);
  }
  return dp_rank;
}

}  // namespace xllm

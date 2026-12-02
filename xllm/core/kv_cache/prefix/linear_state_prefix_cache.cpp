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

#include "core/kv_cache/prefix/linear_state_prefix_cache.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <optional>

namespace xllm {

std::vector<Block> LinearStatePrefixCache::match(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  return match_prefix_blocks<true>(
      token_ids, existed_shared_blocks, mm_data, block_hashes, consumer);
}

size_t LinearStatePrefixCache::insert(
    const Slice<int32_t>& token_ids,
    std::vector<Block>& blocks,
    size_t existed_shared_blocks_num,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  const size_t n_blocks = std::min(
      num_hash_blocks(num_lookahead_tokens_, token_ids.size(), block_size_),
      blocks.size());

  if (n_blocks <= existed_shared_blocks_num) {
    return n_blocks * block_size_;
  }

  const int64_t now = absl::ToUnixMicros(absl::Now());
  DNodeList node_list;

  // Fill `token_hash_key` with the chained hash of block `block_idx`, reusing
  // the precomputed hash when it covers all blocks, otherwise computing it.
  // The block vector may contain invalid placeholders (SWA slid-out slots), so
  // the compute path walks the chain from token 0 rather than seeding from
  // blocks[existed_shared_blocks_num - 1] whose stamped hash is undefined when
  // it is a placeholder. The pre-existed walk hashes tokens in order to catch
  // the parent-hash cursor up.
  const bool use_precomputed = block_hashes.size() >= n_blocks;
  XXH3Key token_hash_key{};
  std::optional<BlockHasher> hasher;
  if (!use_precomputed) {
    hasher.emplace(token_ids, mm_data, block_size_, num_lookahead_tokens_);
    for (size_t b = 0; b < existed_shared_blocks_num; ++b) {
      hasher->compute(b, token_hash_key);
    }
  }
  for (size_t block_idx = existed_shared_blocks_num; block_idx < n_blocks;
       ++block_idx) {
    if (use_precomputed) {
      token_hash_key = block_hashes[block_idx];
    } else {
      hasher->compute(block_idx, token_hash_key);
    }
    // Skip invalid placeholders (e.g. SWA slid-out slots): the chain-hash
    // cursor has already advanced above, but there is no physical block to
    // stamp or emplace here.
    if (!blocks[block_idx].is_valid()) {
      continue;
    }
    blocks[block_idx].set_hash_value(token_hash_key.data);

    auto iter = cached_blocks_.find(token_hash_key);
    if (iter != cached_blocks_.end() && iter->second->producer &&
        iter->second->producer->aborted()) {
      evict_node(iter->second);
      iter = cached_blocks_.end();
    }
    if (iter != cached_blocks_.end()) {
      iter->second->last_access_time = now;

      node_list.splice_front(iter->second);
    } else {
      Node* new_node = new Node();

      new_node->producer = producer;
      new_node->block = blocks[block_idx];
      cached_block_ids_.insert(new_node->block.id());
      new_node->last_access_time = now;

      node_list.push_front(new_node);

      cached_blocks_.emplace(std::make_pair(token_hash_key, new_node));
    }
  }

  const size_t n_tokens = n_blocks * block_size_;
  lru_lst_.splice_to_back(node_list);

  return n_tokens;
}

}  // namespace xllm

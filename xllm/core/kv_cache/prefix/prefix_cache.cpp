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

#include "core/kv_cache/prefix/prefix_cache.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <iostream>
#include <thread>
#include <utility>

#include "core/framework/multimodal/mm_data.h"

namespace xllm {

std::vector<Block> PrefixCache::match(const Slice<int32_t>& token_ids,
                                      const Slice<Block>& existed_shared_blocks,
                                      const MMData& mm_data,
                                      const Slice<XXH3Key>& block_hashes) {
  const size_t n_blocks =
      num_hash_blocks(hasher_type_, token_ids.size(), block_size_);
  if (n_blocks == 0) {
    return std::vector<Block>();
  }

  total_blocks_.fetch_add(n_blocks);
  const int64_t now = absl::ToUnixMicros(absl::Now());

  std::vector<Block> blocks;
  blocks.reserve(n_blocks);
  const size_t start_block = std::min(existed_shared_blocks.size(), n_blocks);
  blocks.insert(blocks.end(),
                existed_shared_blocks.begin(),
                existed_shared_blocks.begin() + start_block);

  DNodeList node_list;

  // Look up one block by its chained hash; on hit, record the block and move
  // its LRU node to the front of the working list. Returns false on miss.
  auto match_block = [&](const XXH3Key& token_hash_key) -> bool {
    auto iter = cached_blocks_.find(token_hash_key);
    if (iter == cached_blocks_.end()) {
      return false;
    }
    blocks.emplace_back(iter->second->block);
    iter->second->last_access_time = now;
    lru_lst_.remove_node(iter->second);
    node_list.push_front(iter->second);
    return true;
  };

  // Fast path: precomputed chained hash covers every matchable block, so we
  // only do hash-table lookups and never recompute a hash.
  if (block_hashes.size() >= n_blocks) {
    for (size_t b = start_block; b < n_blocks; ++b) {
      if (!match_block(block_hashes[b])) {
        break;
      }
    }
  } else {
    // Fallback: compute the chained hash on the fly.
    XXH3Key token_hash_key =
        existed_shared_blocks.empty()
            ? XXH3Key{}
            : XXH3Key{existed_shared_blocks.back().get_immutable_hash_value()};
    auto hasher =
        BlockHasher::create(hasher_type_, mm_data, start_block * block_size_);
    for (size_t b = start_block; b < n_blocks; ++b) {
      const size_t i = b * block_size_;
      const uint8_t* pre_hash_value = (b == 0) ? nullptr : token_hash_key.data;
      hasher->compute(
          token_ids, i, i + block_size_, pre_hash_value, token_hash_key);
      if (!match_block(token_hash_key)) {
        break;
      }
    }
  }

  // update LRU list
  while (!node_list.is_empty()) {
    Node* node = node_list.pop_front();
    lru_lst_.push_back(node);
  }

  matched_blocks_.fetch_add(blocks.size());

  return blocks;
}

size_t PrefixCache::insert(const Slice<int32_t>& token_ids,
                           std::vector<Block>& blocks,
                           size_t existed_shared_blocks_num,
                           const MMData& mm_data,
                           const Slice<XXH3Key>& block_hashes) {
  const int64_t now = absl::ToUnixMicros(absl::Now());
  // align tokens to block boundary
  const size_t n_blocks =
      std::min(num_hash_blocks(hasher_type_, token_ids.size(), block_size_),
               blocks.size());

  if (n_blocks <= existed_shared_blocks_num) {
    return n_blocks * block_size_;
  }
  // truncate the token ids and blocks to boundary

  DNodeList node_list;

  // Fill `token_hash_key` with the chained hash of block `block_idx`, reusing
  // the precomputed hash when it covers all blocks, otherwise computing it.
  // The KV / C4 / C128 prefix is solid (no placeholders), so the compute path
  // seeds the chain in O(1) from the previous block's stamped hash. SWA's
  // slid-out placeholders are handled by LinearStatePrefixCache::insert, which
  // overrides this.
  const bool use_precomputed = block_hashes.size() >= n_blocks;
  XXH3Key token_hash_key = existed_shared_blocks_num == 0
                               ? XXH3Key{}
                               : XXH3Key{blocks[existed_shared_blocks_num - 1]
                                             .get_immutable_hash_value()};
  std::unique_ptr<BlockHasher> hasher;
  if (!use_precomputed) {
    hasher = BlockHasher::create(
        hasher_type_, mm_data, existed_shared_blocks_num * block_size_);
  }
  auto fill_block_hash = [&](size_t block_idx) {
    if (use_precomputed) {
      token_hash_key = block_hashes[block_idx];
      return;
    }
    const size_t i = block_idx * block_size_;
    const uint8_t* pre_hash_value =
        (block_idx == 0) ? nullptr : token_hash_key.data;
    hasher->compute(
        token_ids, i, i + block_size_, pre_hash_value, token_hash_key);
  };

  for (size_t block_idx = existed_shared_blocks_num; block_idx < n_blocks;
       ++block_idx) {
    fill_block_hash(block_idx);
    blocks[block_idx].set_hash_value(token_hash_key.data);

    auto iter = cached_blocks_.find(token_hash_key);
    if (iter != cached_blocks_.end()) {
      iter->second->last_access_time = now;
      iter->second->chain_known = true;
      iter->second->block_index = block_idx;
      iter->second->parent =
          block_idx == 0
              ? std::nullopt
              : std::optional<XXH3Key>(
                    XXH3Key(blocks[block_idx - 1].get_immutable_hash_value()));

      lru_lst_.remove_node(iter->second);
      node_list.push_front(iter->second);
    } else {
      Node* new_node = new Node();

      new_node->block = blocks[block_idx];
      cached_block_ids_.insert(new_node->block.id());
      new_node->last_access_time = now;
      new_node->chain_known = true;
      new_node->block_index = block_idx;
      if (block_idx != 0) {
        new_node->parent =
            XXH3Key(blocks[block_idx - 1].get_immutable_hash_value());
      }

      node_list.push_front(new_node);

      cached_blocks_.emplace(std::make_pair(token_hash_key, new_node));

      num_blocks_++;
      if (event_journal_ && event_journal_->enabled()) {
        std::string parent =
            block_idx == 0
                ? std::string()
                : KVCacheEventJournal::encode_hash(
                      blocks[block_idx - 1].get_immutable_hash_value());
        const size_t begin = block_idx * block_size_;
        std::vector<int32_t> tokens(token_ids.begin() + begin,
                                    token_ids.begin() + begin + block_size_);
        event_journal_->store(
            event_scope_,
            KVCacheEventJournal::encode_hash(token_hash_key.data),
            std::move(parent),
            std::move(tokens),
            static_cast<uint32_t>(block_idx));
      }
    }
  }

  const size_t n_tokens = n_blocks * block_size_;
  while (!node_list.is_empty()) {
    Node* node = node_list.pop_front();
    lru_lst_.push_back(node);
  }

  return n_tokens;
}

size_t PrefixCache::insert(const std::vector<Block>& blocks) {
  Slice<Block> slice(blocks);
  return insert(slice);
}

size_t PrefixCache::insert(Slice<Block>& blocks) {
  const int64_t now = absl::ToUnixMicros(absl::Now());
  DNodeList node_list;
  XXH3Key token_hash_key;

  for (size_t i = 0; i < blocks.size(); i++) {
    if (!blocks[i].is_valid()) {
      continue;
    }
    token_hash_key.set(blocks[i].get_immutable_hash_value());

    auto iter = cached_blocks_.find(token_hash_key);
    if (iter != cached_blocks_.end()) {
      iter->second->last_access_time = now;

      lru_lst_.remove_node(iter->second);
      node_list.push_front(iter->second);
    } else {
      Node* new_node = new Node();

      new_node->block = blocks[i];
      cached_block_ids_.insert(new_node->block.id());
      new_node->last_access_time = now;

      node_list.push_front(new_node);

      cached_blocks_.emplace(std::make_pair(token_hash_key, new_node));

      num_blocks_++;
      if (event_journal_ && event_journal_->enabled()) {
        event_journal_->store_copy(
            event_scope_,
            KVCacheEventJournal::encode_hash(token_hash_key.data));
      }
    }
  }

  while (!node_list.is_empty()) {
    Node* node = node_list.pop_front();
    lru_lst_.push_back(node);
  }

  return blocks.size() * block_size_;
}

Block PrefixCache::find(const XXH3Key& hash) {
  auto iter = cached_blocks_.find(hash);
  if (iter == cached_blocks_.end()) {
    return Block();
  }
  iter->second->last_access_time = absl::ToUnixMicros(absl::Now());
  lru_lst_.move_back(iter->second);
  return iter->second->block;
}

bool PrefixCache::contains(const XXH3Key& hash) const {
  return cached_blocks_.find(hash) != cached_blocks_.end();
}

bool PrefixCache::owns(const Block& block) const {
  return cached_block_ids_.contains(block.id());
}

std::vector<PrefixCacheEntry> PrefixCache::entries() const {
  std::vector<PrefixCacheEntry> result;
  result.reserve(num_blocks_);
  for (const Node* node = lru_lst_.lst_front.next; node != &lru_lst_.lst_back;
       node = node->next) {
    result.emplace_back(PrefixCacheEntry{
        .hash = XXH3Key(node->block.get_immutable_hash_value()),
        .parent = node->parent,
        .dependency = node->dependency,
        .block_id = node->block.id(),
        .block_index = node->block_index,
        .last_access_time = node->last_access_time,
        .chain_known = node->chain_known,
        .evictable = !node->block.is_shared(),
    });
  }
  return result;
}

void PrefixCache::set_dependency(const XXH3Key& hash,
                                 const XXH3Key& dependency) {
  const auto it = cached_blocks_.find(hash);
  if (it != cached_blocks_.end()) {
    it->second->dependency = dependency;
  }
}

PrefixCache::Node* PrefixCache::evict_node(Node* node) {
  Node* next = lru_lst_.remove_node(node);
  const XXH3Key hash(node->block.get_immutable_hash_value());
  cached_blocks_.erase(hash);
  cached_block_ids_.erase(node->block.id());
  if (event_journal_ && event_journal_->enabled()) {
    event_journal_->remove(event_scope_,
                           KVCacheEventJournal::encode_hash(hash.data));
  }
  delete node;
  --num_blocks_;
  return next;
}

bool PrefixCache::evict_block(const XXH3Key& hash) {
  const auto it = cached_blocks_.find(hash);
  if (it == cached_blocks_.end() || it->second->block.is_shared()) {
    return false;
  }
  evict_node(it->second);
  return true;
}

bool PrefixCache::evict_for_reuse(const Block& block) {
  if (block.ref_count() != 2u || !owns(block)) {
    return false;
  }
  const auto it =
      cached_blocks_.find(XXH3Key(block.get_immutable_hash_value()));
  if (it == cached_blocks_.end() || it->second->block.id() != block.id()) {
    return false;
  }
  evict_node(it->second);
  return true;
}

size_t PrefixCache::evict(size_t n_blocks) {
  if (num_blocks_ == 0 || lru_lst_.is_empty()) {
    return 0;
  }

  size_t evict_count = 0;
  Node* iter_node = lru_lst_.get_first();
  while (evict_count < n_blocks) {
    if (lru_lst_.is_last(iter_node)) {
      break;
    }

    if (iter_node->block.is_shared()) {  // in use
      iter_node = iter_node->next;

      continue;
    }

    iter_node = evict_node(iter_node);
    ++evict_count;
  }

  return evict_count;
}

uint32_t PrefixCache::compute_hash_keys(const Slice<int32_t>& token_ids,
                                        std::vector<Block>& blocks,
                                        const size_t cached_blocks) {
  if (blocks.size() == 0) {
    return 0;
  }
  int32_t block_size = blocks[0].size();
  const size_t n_blocks = (token_ids.size() + block_size - 1) / block_size;
  if (blocks.size() > n_blocks) {
    LOG(ERROR) << "token ids do not cover the allocate block.";
    return 0;
  }
  size_t full_block_size =
      std::min(token_ids.size() / block_size, blocks.size());

  for (size_t i = cached_blocks; i < full_block_size; i++) {
    if (i == 0) {
      xxh3_128bits_hash(nullptr,
                        token_ids.slice(i * block_size, (i + 1) * block_size),
                        blocks[i].get_mutable_hash_value());
    } else {
      xxh3_128bits_hash(blocks[i - 1].get_mutable_hash_value(),
                        token_ids.slice(i * block_size, (i + 1) * block_size),
                        blocks[i].get_mutable_hash_value());
    }
  }

  return full_block_size;
}

}  // namespace xllm

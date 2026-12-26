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

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include "core/framework/multimodal/mm_data.h"

namespace xllm {

std::vector<Block> PrefixCache::match(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  return match_prefix_blocks<false>(
      token_ids, existed_shared_blocks, mm_data, block_hashes, consumer);
}

template <bool allow_sparse_hits>
std::vector<Block> PrefixCache::match_prefix_blocks(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  const size_t n_blocks =
      num_hash_blocks(num_lookahead_tokens_, token_ids.size(), block_size_);
  if (n_blocks == 0) {
    return {};
  }

  const int64_t now = absl::ToUnixMicros(absl::Now());
  const size_t start_block = std::min(existed_shared_blocks.size(), n_blocks);
  std::vector<Block> blocks;
  blocks.reserve(n_blocks);
  blocks.insert(blocks.end(),
                existed_shared_blocks.begin(),
                existed_shared_blocks.begin() + start_block);
  DNodeList node_list;
  [[maybe_unused]] size_t keep = start_block;
  auto match_block = [&](const XXH3Key& key) {
    const auto iter = cached_blocks_.find(key);
    if (iter == cached_blocks_.end() ||
        (iter->second->producer &&
         !iter->second->producer->can_reuse(consumer))) {
      if constexpr (allow_sparse_hits) {
        blocks.emplace_back();
      }
      return allow_sparse_hits;
    }
    blocks.emplace_back(iter->second->block);
    iter->second->last_access_time = now;
    node_list.splice_front(iter->second);
    if constexpr (allow_sparse_hits) {
      keep = blocks.size();
    }
    return true;
  };

  if (block_hashes.size() >= n_blocks) {
    for (size_t b = start_block; b < n_blocks; ++b) {
      if (!match_block(block_hashes[b])) {
        break;
      }
    }
  } else {
    XXH3Key token_hash_key =
        existed_shared_blocks.empty()
            ? XXH3Key{}
            : XXH3Key{existed_shared_blocks.back().get_immutable_hash_value()};
    BlockHasher hasher(token_ids, mm_data, block_size_, num_lookahead_tokens_);
    for (size_t b = start_block; b < n_blocks; ++b) {
      hasher.compute(b, token_hash_key);
      if (!match_block(token_hash_key)) {
        break;
      }
    }
  }

  if constexpr (allow_sparse_hits) {
    blocks.resize(keep);
  }
  lru_lst_.splice_to_back(node_list);
  return blocks;
}

template std::vector<Block> PrefixCache::match_prefix_blocks<true>(
    const Slice<int32_t>&,
    const Slice<Block>&,
    const MMData&,
    const Slice<XXH3Key>&,
    const std::shared_ptr<PrefixCacheProducer>&);

size_t PrefixCache::insert(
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
  // The KV / C4 / C128 prefix is solid (no placeholders), so the compute path
  // seeds the chain in O(1) from the previous block's stamped hash. SWA's
  // slid-out placeholders are handled by LinearStatePrefixCache::insert, which
  // overrides this.
  const bool use_precomputed = block_hashes.size() >= n_blocks;
  XXH3Key token_hash_key{};
  std::optional<BlockHasher> hasher;
  if (!use_precomputed) {
    hasher.emplace(token_ids, mm_data, block_size_, num_lookahead_tokens_);
    if (existed_shared_blocks_num != 0) {
      token_hash_key.set(
          blocks[existed_shared_blocks_num - 1].get_immutable_hash_value());
    }
  }
  for (size_t block_idx = existed_shared_blocks_num; block_idx < n_blocks;
       ++block_idx) {
    if (use_precomputed) {
      token_hash_key = block_hashes[block_idx];
    } else {
      hasher->compute(block_idx, token_hash_key);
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
      iter->second->chain_known = true;
      iter->second->block_index = block_idx;
      iter->second->parent =
          block_idx == 0
              ? std::nullopt
              : std::optional<XXH3Key>(
                    XXH3Key(blocks[block_idx - 1].get_immutable_hash_value()));

      node_list.splice_front(iter->second);
    } else {
      Node* new_node = new Node();

      new_node->producer = producer;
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

      if (event_journal_ && event_journal_->enabled()) {
        std::string parent =
            block_idx == 0
                ? std::string()
                : KVCacheEventJournal::encode_hash(
                      blocks[block_idx - 1].get_immutable_hash_value());
        const size_t begin = block_idx * block_size_;
        std::vector<int32_t> tokens(token_ids.begin() + begin,
                                    token_ids.begin() + begin + block_size_);
        new_node->publication = std::make_shared<PrefixCachePublication>(
            event_journal_,
            event_scope_,
            KVCacheEventJournal::encode_hash(token_hash_key.data),
            PrefixCacheEventData{std::move(parent),
                                 std::move(tokens),
                                 static_cast<uint32_t>(block_idx)});
        if (producer) {
          producer->track_publication(new_node->publication);
        } else {
          new_node->publication->publish();
        }
      }
    }
  }

  const size_t n_tokens = n_blocks * block_size_;
  lru_lst_.splice_to_back(node_list);

  return n_tokens;
}

size_t PrefixCache::insert(Slice<Block> blocks,
                           const std::shared_ptr<PrefixCacheProducer>& producer,
                           std::vector<PrefixCacheEventData> event_data) {
  const int64_t now = absl::ToUnixMicros(absl::Now());
  DNodeList node_list;
  XXH3Key token_hash_key;

  for (size_t i = 0; i < blocks.size(); i++) {
    if (!blocks[i].is_valid()) {
      continue;
    }
    token_hash_key.set(blocks[i].get_immutable_hash_value());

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
      new_node->block = blocks[i];
      cached_block_ids_.insert(new_node->block.id());
      new_node->last_access_time = now;

      node_list.push_front(new_node);

      cached_blocks_.emplace(std::make_pair(token_hash_key, new_node));

      if (event_journal_ && event_journal_->enabled()) {
        std::string hash =
            KVCacheEventJournal::encode_hash(token_hash_key.data);
        if (!event_data.empty() && !event_data[i].tokens.empty()) {
          new_node->publication = std::make_shared<PrefixCachePublication>(
              event_journal_,
              event_scope_,
              std::move(hash),
              std::move(event_data[i]));
        } else {
          new_node->publication = std::make_shared<PrefixCachePublication>(
              event_journal_, event_scope_, std::move(hash));
        }
        if (producer) {
          producer->track_publication(new_node->publication);
        } else {
          new_node->publication->publish();
        }
      }
    }
  }

  lru_lst_.splice_to_back(node_list);

  return blocks.size() * block_size_;
}

Block PrefixCache::find_published(const XXH3Key& hash) {
  const auto it = cached_blocks_.find(hash);
  if (it == cached_blocks_.end() ||
      (it->second->producer && !it->second->producer->can_reuse(nullptr))) {
    return {};
  }
  DNodeList hit;
  it->second->last_access_time = absl::ToUnixMicros(absl::Now());
  hit.splice_front(it->second);
  lru_lst_.splice_to_back(hit);
  return it->second->block;
}

bool PrefixCache::contains(
    const XXH3Key& hash,
    const std::shared_ptr<PrefixCacheProducer>& consumer) const {
  const auto it = cached_blocks_.find(hash);
  return it != cached_blocks_.end() &&
         (!it->second->producer || it->second->producer->can_reuse(consumer));
}

bool PrefixCache::owns(const Block& block) const {
  return cached_block_ids_.contains(block.id());
}

std::vector<PrefixCacheEntry> PrefixCache::entries() const {
  std::vector<PrefixCacheEntry> result;
  result.reserve(cached_blocks_.size());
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
        .evictable = can_evict(*node),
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
  Node* next = DNodeList::remove_node(node);
  const XXH3Key hash(node->block.get_immutable_hash_value());
  cached_blocks_.erase(hash);
  cached_block_ids_.erase(node->block.id());
  delete node;
  return next;
}

bool PrefixCache::evict_block(const XXH3Key& hash) {
  const auto it = cached_blocks_.find(hash);
  if (it == cached_blocks_.end() || !can_evict(*it->second)) {
    return false;
  }
  evict_node(it->second);
  return true;
}

PrefixCache::Node* PrefixCache::find_reusable_node(const Block& block) const {
  if (block.ref_count() != 2u) {
    return nullptr;
  }
  const auto it =
      cached_blocks_.find(XXH3Key(block.get_immutable_hash_value()));
  if (it == cached_blocks_.end() || it->second->block.id() != block.id() ||
      (it->second->producer && !it->second->producer->reclaimable())) {
    return nullptr;
  }
  return it->second;
}

bool PrefixCache::evict_for_reuse(const Block& block) {
  Node* node = find_reusable_node(block);
  if (!node) {
    return false;
  }
  evict_node(node);
  return true;
}

size_t PrefixCache::evict(size_t n_blocks) {
  size_t evict_count = 0;
  Node* iter_node = lru_lst_.lst_front.next;
  while (evict_count < n_blocks && iter_node != &lru_lst_.lst_back) {
    if (!can_evict(*iter_node)) {
      iter_node = iter_node->next;

      continue;
    }

    iter_node = evict_node(iter_node);
    ++evict_count;
  }

  return evict_count;
}

}  // namespace xllm

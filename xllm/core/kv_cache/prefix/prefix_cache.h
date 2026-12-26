/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/multimodal/mm_data.h"
#include "core/kv_cache/block/block.h"
#include "core/kv_cache/events/kv_cache_event_journal.h"
#include "core/kv_cache/prefix/block_hasher.h"
#include "core/kv_cache/prefix/prefix_cache_entry.h"
#include "core/kv_cache/prefix/prefix_cache_producer.h"
#include "core/kv_cache/prefix/prefix_cache_publication.h"
#include "util/hash_util.h"
#include "util/slice.h"

namespace xllm {

// LRU-evicted prefix cache keyed by chained per-block hash. Solid-prefix
// match by default; LinearStatePrefixCache overrides match with a
// gap-tolerant walk for SWA / LINEAR leaves.
class PrefixCache {
 public:
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache(PrefixCache&&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;
  PrefixCache& operator=(PrefixCache&&) = delete;

  explicit PrefixCache(uint32_t block_size, size_t num_lookahead_tokens = 0)
      : block_size_(block_size), num_lookahead_tokens_(num_lookahead_tokens) {}

  virtual ~PrefixCache() = default;

  void set_event_sink(std::shared_ptr<KVCacheEventJournal> journal,
                      KVCacheEventScope scope) {
    event_journal_ = std::move(journal);
    event_scope_ = std::move(scope);
  }

  // Pending entries require the same batch or a submitted producer in the
  // consumer's ordered execution domain. An absent consumer sees completed KV.
  // Solid-prefix probe: walks the chain per block position, stops on the
  // first miss. Reach in tokens is `returned.size() * block_size_`.
  // When `block_hashes` covers all matchable blocks it is consumed as-is;
  // otherwise the chain is computed on the fly from `token_ids` / `mm_data`.
  virtual std::vector<Block> match(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {},
      const std::shared_ptr<PrefixCacheProducer>& consumer = {});

  // Insert blocks[existed_shared_blocks_num, n_blocks) into the cache and
  // stamp their chain hash. Assumes a solid prefix (no placeholders): the
  // compute path seeds the chain in O(1) from blocks[existed_shared_blocks_num
  // - 1]'s stamped hash. When `block_hashes` covers all inserted blocks it is
  // consumed as-is; otherwise the chain is computed on the fly. Returns the
  // token span of the walked range. LinearStatePrefixCache overrides this to
  // tolerate SWA slid-out placeholders.
  virtual size_t insert(
      const Slice<int32_t>& token_ids,
      std::vector<Block>& blocks,
      size_t existed_shared_blocks_num = 0,
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {},
      const std::shared_ptr<PrefixCacheProducer>& producer = {});

  // Event data, when present, follows the same block order and moves into each
  // new publication. Empty data retains metadata lookup for existing copies.
  // Insert already-hashed blocks (hash stamped by the caller). Completed
  // copies may supply one metadata record per block, independently of the
  // source tier's event publication. Empty metadata reuses journal content.
  size_t insert(Slice<Block> blocks,
                const std::shared_ptr<PrefixCacheProducer>& producer = {},
                std::vector<PrefixCacheEventData> event_data = {});

  Block find_published(const XXH3Key& hash);
  bool contains(
      const XXH3Key& hash,
      const std::shared_ptr<PrefixCacheProducer>& consumer = {}) const;

  // Physical ownership is independent of a handle's hash: transfer aliases
  // may have been copied before publication stamped the sequence's handles.
  bool owns(const Block& block) const;

  // Evict up to `n_blocks` LRU-oldest entries. Returns the number evicted.
  size_t evict(size_t n_blocks);

  std::vector<PrefixCacheEntry> entries() const;
  bool evict_block(const XXH3Key& hash);
  // The cache alias can be removed for reuse only when the sequence and
  // cache are the sole owners and the producer has finished.
  bool can_evict_for_reuse(const Block& block) const {
    return find_reusable_node(block) != nullptr;
  }
  bool evict_for_reuse(const Block& block);
  void set_dependency(const XXH3Key& hash, const XXH3Key& dependency);

  size_t num_blocks() const { return cached_blocks_.size(); }

 protected:
  template <bool allow_sparse_hits>
  std::vector<Block> match_prefix_blocks(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks,
      const MMData& mm_data,
      const Slice<XXH3Key>& block_hashes,
      const std::shared_ptr<PrefixCacheProducer>& consumer);

  std::shared_ptr<KVCacheEventJournal> event_journal_;
  KVCacheEventScope event_scope_;
  class Node final {
   public:
    ~Node() {
      if (publication) {
        publication->remove();
      }
    }

    Block block;
    std::shared_ptr<PrefixCacheProducer> producer;
    std::shared_ptr<PrefixCachePublication> publication;
    std::optional<XXH3Key> parent;
    std::optional<XXH3Key> dependency;
    bool chain_known = false;
    size_t block_index = 0;
    int64_t last_access_time = 0;
    Node* prev = nullptr;
    Node* next = nullptr;
  };

  class DNodeList final {
   public:
    DNodeList() {
      lst_front.next = &lst_back;
      lst_back.prev = &lst_front;
    }

    ~DNodeList() {
      Node* node = lst_front.next;
      while (node != &lst_back) {
        Node* next = node->next;
        delete node;
        node = next;
      }
    }

    static Node* remove_node(Node* node) {
      Node* next_node = node->next;
      node->prev->next = next_node;
      next_node->prev = node->prev;
      return next_node;
    }

    void push_front(Node* node) {
      node->next = lst_front.next;
      lst_front.next->prev = node;
      node->prev = &lst_front;
      lst_front.next = node;
    }

    void splice_front(Node* node) {
      remove_node(node);
      push_front(node);
    }

    void splice_to_back(DNodeList& source) {
      Node* first = source.lst_front.next;
      if (first == &source.lst_back) {
        return;
      }
      Node* last = source.lst_back.prev;
      lst_back.prev->next = first;
      first->prev = lst_back.prev;
      last->next = &lst_back;
      lst_back.prev = last;
      source.lst_front.next = &source.lst_back;
      source.lst_back.prev = &source.lst_front;
    }

    Node lst_front;
    Node lst_back;
  };

  DNodeList lru_lst_;
  uint32_t block_size_;
  size_t num_lookahead_tokens_;
  std::unordered_map<XXH3Key, Node*, FixedStringKeyHash, FixedStringKeyEqual>
      cached_blocks_;

  std::unordered_set<int32_t> cached_block_ids_;

  static bool can_evict(const Node& node) {
    return !node.block.is_shared() &&
           (!node.producer || node.producer->reclaimable());
  }
  Node* evict_node(Node* node);

 private:
  Node* find_reusable_node(const Block& block) const;
};

}  // namespace xllm

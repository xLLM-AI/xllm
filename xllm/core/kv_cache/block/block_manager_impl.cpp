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

#include "core/kv_cache/block/block_manager_impl.h"

#include <algorithm>
#include <iterator>

#include "core/framework/request/sequence.h"
#include "core/kv_cache/prefix/prefix_cache_factory.h"
namespace xllm {

BlockManagerImpl::BlockManagerImpl(const Options& options)
    : BlockManager(options) {
  CHECK_GT(options.num_blocks(), 0) << "No blocks to allocate";
  if (options_.enable_prefix_cache()) {
    prefix_cache_ = create_prefix_cache(options.block_size(),
                                        options.num_lookahead_tokens(),
                                        options.block_type());
    if (options.event_journal()) {
      prefix_cache_->set_event_sink(options.event_journal(),
                                    options.event_scope());
    }
  }

  const size_t total_blocks = options_.num_blocks();
  if (options_.shared_block_pool()) {
    CHECK_EQ(total_blocks, options_.shared_block_pool()->num_slots());
    block_active_.resize(total_blocks);
    return;
  }
  const size_t usable_blocks = total_blocks - 1;
  num_free_blocks_.store(usable_blocks, std::memory_order_relaxed);
  block_active_.resize(total_blocks);
  free_blocks_.reserve(usable_blocks);
  for (size_t id = usable_blocks; id > 0; --id) {
    free_blocks_.push_back(static_cast<int32_t>(id));
  }
}

CacheBlockCapacity BlockManagerImpl::capacity_snapshot() const {
  const auto& shared_pool = options_.shared_block_pool();
  if (!shared_pool) {
    return BlockManager::capacity_snapshot();
  }
  // Legacy num_used/total_blocks report weighted slots or bytes in shared
  // mode. The partition snapshot always counts logical handles.
  const size_t configured = shared_pool->num_slots() - 1;
  return {.configured_blocks = configured,
          .free_blocks = num_free_blocks(),
          .used_blocks = num_used_blocks_.load(std::memory_order_relaxed),
          .prefix_cached_blocks = num_blocks_in_prefix_cache(),
          .admission_blocks =
              std::min(configured,
                       shared_pool->num_total_slots() /
                           shared_pool->slots_per_block(block_type()))};
}

std::vector<Block> BlockManagerImpl::allocate(size_t num_blocks) {
  return allocate_with_placement(num_blocks, nullptr);
}

std::vector<Block> BlockManagerImpl::allocate_with_placement(
    size_t num_blocks,
    const void* placement_hint) {
  if (const auto& pool = options_.shared_block_pool()) {
    const BlockType block_type = this->block_type();
    std::vector<int32_t> ids =
        pool->allocate(num_blocks, block_type, placement_hint);
    // Composite coordinates typed-slab victims across leaves; coarse legacy
    // pools retain their leaf-local cache reclamation.
    while (ids.size() != num_blocks && !pool->uses_slabs() &&
           evict_prefix_cache(1) != 0) {
      ids = pool->allocate(num_blocks, block_type);
    }
    std::vector<Block> blocks;
    blocks.reserve(ids.size());
    for (int32_t block_id : ids) {
      CHECK(try_activate_block(block_id));
      blocks.emplace_back(block_id, this);
    }
    num_used_blocks_.fetch_add(ids.size(), std::memory_order_relaxed);
    return blocks;
  }
  const size_t free_blocks = num_free_blocks();
  if (num_blocks > free_blocks) {
    const size_t required = num_blocks - free_blocks;
    if (evict_prefix_cache(required) < required) {
      return {};
    }
    if (num_blocks > num_free_blocks()) {
      LOG(WARNING) << "Potential block leak, free blocks in allocator: "
                   << num_free_blocks_ << " blocks in prefix cache: "
                   << num_blocks_in_prefix_cache();
      return {};
    }
  }
  std::vector<Block> blocks;
  blocks.reserve(num_blocks);
  for (uint32_t i = 0; i < num_blocks; ++i) {
    size_t prev_count =
        num_free_blocks_.fetch_sub(1, std::memory_order_relaxed);
    const int32_t block_id = free_blocks_[prev_count - 1];
    CHECK(try_activate_block(block_id))
        << "block " << block_id << " usage accounted repeatedly";
    blocks.emplace_back(block_id, this);
  }

  num_used_blocks_.fetch_add(num_blocks, std::memory_order_relaxed);
  return blocks;
}

bool BlockManagerImpl::try_activate_block(int32_t block_id) {
  CHECK_LT(static_cast<size_t>(block_id), block_active_.size());
  uint8_t& active = block_active_[block_id];
  if (active) {
    return false;
  }
  active = true;
  return true;
}

bool BlockManagerImpl::deactivate_block(int32_t block_id) {
  CHECK_LT(static_cast<size_t>(block_id), block_active_.size());
  uint8_t& active = block_active_[block_id];
  if (!active) {
    return false;
  }
  active = false;
  const size_t previous =
      num_used_blocks_.fetch_sub(/*arg=*/1, std::memory_order_relaxed);
  CHECK_GT(previous, 0u) << "Cannot release block " << block_id
                         << " with zero used blocks";
  return true;
}

void BlockManagerImpl::deallocate(const Slice<Block>& blocks) {
  for (const auto& block : blocks) {
    if (!block.is_valid()) {
      continue;
    }
    // Prefix-cache blocks may be shared by cache aliases, so only drop
    // effective usage when no sequence owner remains. Without prefix cache,
    // deallocate() keeps shared physical usage pinned by any remaining alias;
    // standalone pools retain their existing logical release behavior. The
    // physical id returns only when the last Block alias is dropped.
    const bool logically_released =
        options_.enable_prefix_cache()
            ? block.ref_count() <= 2u
            : (!options_.shared_block_pool() || block.ref_count() == 1u);
    if (!logically_released || !deactivate_block(block.id())) {
      continue;
    }
    if (const auto& pool = options_.shared_block_pool()) {
      pool->mark_inactive(block.id(), block_type());
    }
  }
}

void BlockManagerImpl::release(std::span<Block> blocks) {
  for (Block& block : blocks) {
    if (block.is_valid() && prefix_cache_ && block.ref_count() == 2u &&
        prefix_cache_->owns(block)) {
      deallocate(Slice<Block>(&block, /*size=*/1));
    }
    // Uncached blocks remain active until free() retires their final alias.
    block = Block();
  }
}

size_t BlockManagerImpl::evict_prefix_cache(size_t num_blocks) {
  if (!prefix_cache_) {
    return 0;
  }
  AUTO_COUNTER(prefix_cache_latency_seconds_evict);
  return prefix_cache_->evict(num_blocks);
}

std::vector<PrefixCacheEntry> BlockManagerImpl::prefix_cache_entries() const {
  return prefix_cache_ ? prefix_cache_->entries()
                       : std::vector<PrefixCacheEntry>{};
}

bool BlockManagerImpl::evict_cached_block(const XXH3Key& hash) {
  return prefix_cache_ && prefix_cache_->evict_block(hash);
}

void BlockManagerImpl::set_prefix_dependency(const XXH3Key& hash,
                                             const XXH3Key& dependency) {
  if (prefix_cache_) {
    prefix_cache_->set_dependency(hash, dependency);
  }
}

Block BlockManagerImpl::acquire_cached(const XXH3Key& hash) {
  if (!prefix_cache_) {
    return {};
  }
  Block block = prefix_cache_->find_published(hash);
  if (block.is_valid()) {
    activate_cached_blocks(Slice<Block>(&block, 1));
  }
  return block;
}

std::vector<Block> BlockManagerImpl::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  // only allocate shared blocks for prefix caching prefill sequences
  if (options_.enable_prefix_cache()) {
    AUTO_COUNTER(prefix_cache_latency_seconds_match);

    std::vector<Block> shared_blocks = prefix_cache_->match(
        token_ids, existed_shared_blocks, mm_data, block_hashes, consumer);

    const size_t prefix_length = shared_blocks.size() * block_size();
    VLOG(1) << "Prefix cache matched " << shared_blocks.size()
            << " blocks, prefix_length=" << prefix_length;

    activate_cached_blocks(shared_blocks);
    return shared_blocks;
  }
  return {};
}

void BlockManagerImpl::activate_cached_blocks(const Slice<Block>& blocks) {
  const auto& pool = options_.shared_block_pool();
  const BlockType block_type = this->block_type();
  size_t num_activated = 0;
  for (const Block& block : blocks) {
    if (block.is_valid() && try_activate_block(block.id())) {
      ++num_activated;
      if (pool) {
        pool->mark_active(block.id(), block_type);
      }
    }
  }
  if (num_activated != 0) {
    num_used_blocks_.fetch_add(num_activated, std::memory_order_relaxed);
  }
}

void BlockManagerImpl::cache(
    const Slice<int32_t>& token_ids,
    std::vector<Block>& blocks,
    size_t existed_shared_blocks_num,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  if (options_.enable_prefix_cache()) {
    AUTO_COUNTER(prefix_cache_latency_seconds_insert);
    // Add the kv cache to the prefix cache
    prefix_cache_->insert(token_ids,
                          blocks,
                          existed_shared_blocks_num,
                          mm_data,
                          block_hashes,
                          producer);
  }
}

void BlockManagerImpl::cache(const std::vector<Block>& blocks,
                             std::vector<PrefixCacheEventData> event_data) {
  if (options_.enable_prefix_cache()) {
    AUTO_COUNTER(prefix_cache_latency_seconds_insert);
    // Add the kv cache to the prefix cache
    prefix_cache_->insert(blocks, {}, std::move(event_data));
  }
}

// caller should make sure the block_id is valid
void BlockManagerImpl::free(int32_t block_id) {
  if (const auto& pool = options_.shared_block_pool()) {
    deactivate_block(block_id);
    pool->release(block_id, block_type());
    return;
  }
  // do nothing for reserved block 0
  if (block_id != 0) {
    deactivate_block(block_id);
    size_t prev_count =
        num_free_blocks_.fetch_add(1, std::memory_order_relaxed);
    CHECK(prev_count < free_blocks_.size());
    free_blocks_[prev_count] = block_id;
  }
}

std::vector<Block> BlockManagerImpl::reserve_growth_blocks(
    size_t count,
    Sequence* seq,
    const Slice<Block>& recyclable,
    std::vector<size_t>* recycled_positions) {
  const auto& pool = options_.shared_block_pool();
  const auto allocate_growth = [&](size_t size) {
    return pool && pool->uses_slabs() ? allocate_with_placement(size, seq)
                                      : allocate(size);
  };
  std::vector<Block> blocks = allocate_growth(count);
  if (blocks.size() == count) {
    return blocks;
  }
  Block::release(std::move(blocks));
  blocks.clear();
  blocks.reserve(count);
  recycled_positions->reserve(std::min(count, recyclable.size()));
  for (size_t index = 0; index < recyclable.size(); ++index) {
    const Block& block = recyclable[index];
    if (blocks.size() == count) {
      break;
    }
    if (!block.is_valid()) {
      continue;
    }
    if (block.ref_count() == 1u ||
        (prefix_cache_ && prefix_cache_->evict_for_reuse(block))) {
      blocks.emplace_back(block);
      recycled_positions->emplace_back(index);
    }
  }
  const size_t remaining = count - blocks.size();
  std::vector<Block> allocated = allocate_growth(remaining);
  if (allocated.size() != remaining) {
    Block::release(std::move(allocated));
    Block::release(std::move(blocks));
    recycled_positions->clear();
    return {};
  }
  std::move(allocated.begin(), allocated.end(), std::back_inserter(blocks));
  return blocks;
}

std::optional<CacheGrowthReservation> BlockManagerImpl::reserve_for_sequence(
    Sequence* seq,
    const KVCacheState& kv_state,
    size_t num_tokens) {
  if (seq == nullptr) {
    return std::nullopt;
  }
  const HistoryGrowthPlan plan = plan_history_growth(kv_state, num_tokens);
  const size_t num_additional = plan.additional_blocks();
  if (num_additional == 0) {
    return CacheGrowthReservation();
  }
  const auto& pool = options_.shared_block_pool();
  std::vector<Block> blocks = pool && pool->uses_slabs()
                                  ? allocate_with_placement(num_additional, seq)
                                  : allocate(num_additional);
  if (blocks.size() != num_additional) {
    return std::nullopt;
  }
  return CacheGrowthReservation(std::move(blocks));
}

bool BlockManagerImpl::allocate_for_prefetch(Sequence* seq, size_t num_tokens) {
  if (seq == nullptr) {
    return false;
  }

  KVCacheState& host_state = seq->host_kv_state();
  const CachePartitionId& partition_id = this->partition_id();
  const BlockType block_type = this->block_type();
  host_state.bind_partition(
      partition_id, legacy_cache_retention(block_type), block_type);
  const uint32_t block_size = static_cast<uint32_t>(this->block_size());
  const size_t target_blocks = num_tokens / block_size;
  const size_t shared_blocks = host_state.shared_blocks_num(partition_id);
  const size_t cached_blocks = host_state.num_cached_blocks(partition_id);
  std::vector<Block> blocks = host_state.take_blocks(partition_id);
  blocks.resize(target_blocks);

  std::vector<size_t> missing;
  missing.reserve(target_blocks);
  for (size_t index = 0; index < target_blocks; ++index) {
    if (!blocks[index].is_valid()) {
      missing.emplace_back(index);
    }
  }

  const Slice<XXH3Key> hashes =
      seq->block_hashes(block_size, options_.num_lookahead_tokens());
  CHECK_GE(hashes.size(), target_blocks);
  const bool complete = allocate_missing_blocks(missing, hashes, blocks, seq);

  if (!blocks.empty()) {
    host_state.replace_composite_blocks(partition_id,
                                        std::move(blocks),
                                        std::min(shared_blocks, target_blocks),
                                        std::min(cached_blocks, target_blocks));
  }
  return complete;
}

bool BlockManagerImpl::allocate_missing_blocks(
    const std::vector<size_t>& missing,
    const Slice<XXH3Key>& hashes,
    std::vector<Block>& blocks,
    const Sequence* placement_hint) {
  const auto& pool = options_.shared_block_pool();
  const bool use_placement = placement_hint && pool && pool->uses_slabs();
  const auto allocate_prefetch = [&](size_t count) {
    return use_placement ? allocate_with_placement(count, placement_hint)
                         : allocate(count);
  };
  const size_t num_missing_blocks = missing.size();
  const size_t allocatable = std::min(
      num_missing_blocks, num_free_blocks() + num_blocks_in_prefix_cache());
  std::vector<Block> allocated = allocate_prefetch(allocatable);
  if (allocated.empty() && allocatable > 0) {
    allocated =
        allocate_prefetch(std::min(num_missing_blocks, num_free_blocks()));
  }
  for (size_t index = 0; index < allocated.size(); ++index) {
    const size_t block_index = missing[index];
    allocated[index].set_hash_value(hashes[block_index].data);
    blocks[block_index] = std::move(allocated[index]);
  }
  return allocated.size() == num_missing_blocks;
}

void BlockManagerImpl::trim_prefetch_blocks(Sequence& seq,
                                            size_t max_hit_tokens) {
  KVCacheState& host_state = seq.host_kv_state();
  const CachePartitionId& partition_id = this->partition_id();
  const BlockType block_type = this->block_type();
  host_state.bind_partition(
      partition_id, legacy_cache_retention(block_type), block_type);
  const uint32_t block_size = static_cast<uint32_t>(this->block_size());
  const size_t num_lookahead_tokens = options_.num_lookahead_tokens();
  const size_t keep = std::min(max_hit_tokens / block_size,
                               host_state.num_blocks(partition_id));
  const size_t cached =
      std::min(host_state.num_cached_blocks(partition_id), keep);
  std::vector<Block> blocks = host_state.take_blocks(partition_id);
  if (blocks.size() > keep) {
    deallocate(Slice<Block>(blocks).slice(keep, blocks.size()));
    blocks.resize(keep);
  }

  if (blocks.empty()) {
    host_state.erase_blocks(partition_id);
    return;
  }

  // Store prefetch owns newly materialized Host blocks until this point. Once
  // the gate boundary is known, publish exactly the retained range and make
  // both state cursors describe that published logical range.
  cache(seq.hash_tokens(num_lookahead_tokens),
        blocks,
        cached,
        seq.mm_data(),
        seq.block_hashes(block_size, num_lookahead_tokens));
  host_state.replace_composite_blocks(
      partition_id, std::move(blocks), keep, keep);
}

}  // namespace xllm

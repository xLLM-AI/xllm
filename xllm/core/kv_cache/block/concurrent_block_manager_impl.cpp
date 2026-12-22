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

#include "core/kv_cache/block/concurrent_block_manager_impl.h"

#include <utility>

#include "core/framework/request/sequence.h"

namespace xllm {

ConcurrentBlockManagerImpl::ConcurrentBlockManagerImpl(
    std::unique_ptr<BlockManager> inner)
    : BlockManager(inner->options()), inner_(std::move(inner)) {}

std::vector<Block> ConcurrentBlockManagerImpl::allocate(
    size_t num_blocks,
    const void* placement_hint) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  std::vector<Block> blocks = inner_->allocate(num_blocks, placement_hint);
  // Route Block dtor -> free through this wrapper so the wrapper's lock covers
  // the free path. inner_ remains the physical owner; free(id) re-acquires the
  // wrapper lock and forwards.
  for (Block& block : blocks) {
    block.set_manager(this);
  }
  return blocks;
}

void ConcurrentBlockManagerImpl::deallocate(const Slice<Block>& blocks) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->deallocate(blocks);
}

void ConcurrentBlockManagerImpl::release(std::span<Block> blocks) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->release(blocks);
}

void ConcurrentBlockManagerImpl::free(int32_t block_id) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->free(block_id);
}

Block ConcurrentBlockManagerImpl::acquire_cached(const XXH3Key& hash) {
  std::lock_guard lock(mutex_);
  auto block = inner_->acquire_cached(hash);
  if (block.is_valid()) {
    block.set_manager(this);
  }
  return block;
}

std::vector<Block> ConcurrentBlockManagerImpl::allocate_shared(
    const Slice<int32_t>& token_ids,
    const Slice<Block>& existed_shared_blocks,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& consumer) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  std::vector<Block> blocks = inner_->allocate_shared(
      token_ids, existed_shared_blocks, mm_data, block_hashes, consumer);
  for (Block& block : blocks) {
    block.set_manager(this);
  }
  return blocks;
}

void ConcurrentBlockManagerImpl::cache(
    const Slice<int32_t>& token_ids,
    std::vector<Block>& blocks,
    size_t existed_shared_blocks_num,
    const MMData& mm_data,
    const Slice<XXH3Key>& block_hashes,
    const std::shared_ptr<PrefixCacheProducer>& producer) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->cache(token_ids,
                blocks,
                existed_shared_blocks_num,
                mm_data,
                block_hashes,
                producer);
}

void ConcurrentBlockManagerImpl::cache(
    const std::vector<Block>& blocks,
    std::vector<PrefixCacheEventData> event_data) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->cache(blocks, std::move(event_data));
}

std::optional<CacheGrowthReservation>
ConcurrentBlockManagerImpl::reserve_window_blocks(size_t count,
                                                  const Slice<Block>& expired) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto reservation = inner_->reserve_window_blocks(count, expired);
  if (reservation) {
    reservation->set_block_manager(this);
  }
  return reservation;
}

std::optional<CacheGrowthReservation>
ConcurrentBlockManagerImpl::reserve_for_sequence(Sequence* seq,
                                                 const KVCacheState& kv_state,
                                                 size_t num_tokens) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto blocks = inner_->reserve_for_sequence(seq, kv_state, num_tokens);
  if (blocks.has_value()) {
    blocks->set_block_manager(this);
  }
  return blocks;
}

void ConcurrentBlockManagerImpl::commit_for_sequence(
    Sequence* seq,
    KVCacheState& kv_state,
    const CacheGrowthReservation& reserved) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->commit_for_sequence(seq, kv_state, reserved);
}

bool ConcurrentBlockManagerImpl::allocate_for_prefetch(Sequence* seq,
                                                       size_t num_tokens) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const bool complete = inner_->allocate_for_prefetch(seq, num_tokens);
  if (seq != nullptr) {
    std::vector<Block>* blocks =
        seq->host_kv_state().mutable_blocks(partition_id());
    for (Block& block : *blocks) {
      if (block.is_valid()) {
        block.set_manager(this);
      }
    }
  }
  return complete;
}

void ConcurrentBlockManagerImpl::trim_prefetch_blocks(Sequence& seq,
                                                      size_t max_hit_tokens) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->trim_prefetch_blocks(seq, max_hit_tokens);
  std::vector<Block>* blocks =
      seq.host_kv_state().mutable_blocks(partition_id());
  for (Block& block : *blocks) {
    if (block.is_valid()) {
      block.set_manager(this);
    }
  }
}

size_t ConcurrentBlockManagerImpl::evict_prefix_cache(size_t num_blocks) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->evict_prefix_cache(num_blocks);
}

std::vector<PrefixCacheEntry> ConcurrentBlockManagerImpl::prefix_cache_entries()
    const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->prefix_cache_entries();
}

bool ConcurrentBlockManagerImpl::evict_cached_block(const XXH3Key& hash) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->evict_cached_block(hash);
}

void ConcurrentBlockManagerImpl::set_prefix_dependency(
    const XXH3Key& hash,
    const XXH3Key& dependency) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->set_prefix_dependency(hash, dependency);
}

CacheBlockGrowthRequirements
ConcurrentBlockManagerImpl::cache_growth_requirements(
    const Sequence& sequence,
    const KVCacheState& kv_state,
    size_t num_tokens) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->cache_growth_requirements(sequence, kv_state, num_tokens);
}

CacheBlockCapacity ConcurrentBlockManagerImpl::capacity_snapshot() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->capacity_snapshot();
}

size_t ConcurrentBlockManagerImpl::num_blocks_in_prefix_cache() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->num_blocks_in_prefix_cache();
}

size_t ConcurrentBlockManagerImpl::num_free_blocks() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->num_free_blocks();
}

size_t ConcurrentBlockManagerImpl::num_used_blocks() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->num_used_blocks();
}

size_t ConcurrentBlockManagerImpl::num_total_blocks() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->num_total_blocks();
}

size_t ConcurrentBlockManagerImpl::admission_capacity() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->admission_capacity();
}

double ConcurrentBlockManagerImpl::kv_cache_utilization() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return inner_->kv_cache_utilization();
}

void ConcurrentBlockManagerImpl::reserve_virtual_memory_padding_blocks() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  inner_->reserve_virtual_memory_padding_blocks();
}

}  // namespace xllm

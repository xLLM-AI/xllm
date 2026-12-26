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

#include "core/kv_cache/block/vmm_history_block_manager.h"

#include <glog/logging.h>

#include <utility>

namespace xllm {

VmmKVBlockPool::~VmmKVBlockPool() {
  if (!padding_.empty()) {
    release(std::move(padding_));
  }
}

void VmmKVBlockPool::reserve_padding(VmmKVBlocks padding) {
  CHECK(reserve(padding)) << "Failed to map virtual history padding";
  padding_ = std::move(padding);
}

bool VmmKVBlockPool::reserve(VmmKVBlocks blocks) {
  std::vector<VmmKVBlocks> ranks(dp_rank_ + 1);
  ranks.back() = std::move(blocks);
  return allocator_.reserve_blocks(model_id_, std::move(ranks));
}

bool VmmKVBlockPool::reserve_growth(std::span<const Growth> growth) {
  const auto map = [&]() {
    VmmKVBlocks histories;
    histories.reserve(growth.size());
    for (const auto& [leaf, reservation] : growth) {
      const VmmKVPartition partition{CacheNamespace::MAIN,
                                     leaf.partition_id().ordinal};
      auto& ids = histories.emplace_back(partition).block_ids;
      ids.reserve(reservation.size());
      for (const Block& block : reservation.blocks()) {
        ids.emplace_back(block.id());
      }
    }
    return reserve(std::move(histories));
  };
  if (map()) {
    return true;
  }
  // An elastic pool can run out of pages before it runs out of logical IDs.
  // Drop the unmapped handles first so evicted IDs are next on the free list.
  // Retry once, keeping the resident window reservation intact.
  bool reclaimed = false;
  for (const auto& [leaf, reservation] : growth) {
    if (leaf.num_blocks_in_prefix_cache() == 0) {
      continue;
    }
    const size_t count = reservation.size();
    reservation = CacheGrowthReservation();
    reclaimed |= leaf.evict_prefix_cache(count) != 0;
    auto replacement = leaf.reserve_history_blocks(count);
    if (!replacement) {
      return false;
    }
    reservation = std::move(*replacement);
  }
  return reclaimed && map();
}

void VmmKVBlockPool::release(VmmKVBlocks blocks) {
  std::vector<VmmKVBlocks> ranks(dp_rank_ + 1);
  ranks.back() = std::move(blocks);
  CHECK(allocator_.release_blocks(model_id_, std::move(ranks)))
      << "Cannot recycle virtual history with unconfirmed mappings";
}

VmmHistoryBlockManager::~VmmHistoryBlockManager() {
  // Destroy cache aliases while free() still dispatches to this leaf.
  batching_ = true;
  prefix_cache_.reset();
  release_mappings();
}

std::optional<CacheGrowthReservation>
VmmHistoryBlockManager::reserve_history_blocks(size_t count,
                                               SlabPlacement* placement) {
  // Composite growth maps these IDs together with the other histories.
  auto blocks = BlockManagerImpl::allocate(count, placement);
  if (blocks.size() != count) {
    return std::nullopt;
  }
  return CacheGrowthReservation(std::move(blocks));
}

std::vector<Block> VmmHistoryBlockManager::allocate(size_t count,
                                                    SlabPlacement* placement) {
  auto reservation = reserve_history_blocks(count, placement);
  if (!reservation || !count) {
    return {};
  }
  const VmmKVBlockPool::Growth growth{*this, *reservation};
  if (!options_.virtual_block_pool()->reserve_growth({&growth, 1})) {
    return {};
  }
  return std::move(*reservation).take_blocks();
}

void VmmHistoryBlockManager::free(int32_t block_id) {
  retired_.emplace_back(block_id);
  if (!batching_) {
    release_mappings();
  }
}

void VmmHistoryBlockManager::release(std::span<Block> blocks) {
  // Collect final references during a bulk drop to avoid one RPC per block.
  batching_ = true;
  BlockManagerImpl::release(blocks);
  batching_ = false;
  release_mappings();
}

size_t VmmHistoryBlockManager::evict_prefix_cache(size_t count) {
  batching_ = true;
  const size_t evicted = BlockManagerImpl::evict_prefix_cache(count);
  batching_ = false;
  release_mappings();
  return evicted;
}

void VmmHistoryBlockManager::release_mappings() {
  if (retired_.empty()) {
    return;
  }
  const VmmKVPartition partition{CacheNamespace::MAIN, partition_id().ordinal};
  VmmKVBlocks blocks;
  blocks.emplace_back(partition, retired_);
  options_.virtual_block_pool()->release(std::move(blocks));
  for (const int32_t id : retired_) {
    BlockManagerImpl::free(id);
  }
  retired_.clear();
}

}  // namespace xllm

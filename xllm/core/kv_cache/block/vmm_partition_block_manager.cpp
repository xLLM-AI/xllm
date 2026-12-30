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

#include "core/kv_cache/block/vmm_partition_block_manager.h"

#include <glog/logging.h>

#include <algorithm>
#include <utility>

#include "core/kv_cache/block/linear_state_block_manager.h"
#include "core/kv_cache/block/sliding_window_block_manager.h"

namespace xllm {

VmmKVBlockPool::~VmmKVBlockPool() {
  if (!padding_.empty()) {
    release(std::move(padding_));
  }
}

void VmmKVBlockPool::reserve_padding(VmmKVBlocks padding) {
  CHECK(reserve(padding)) << "Failed to map virtual cache padding";
  padding_ = std::move(padding);
}

void VmmKVBlockPool::append_draft_blocks(VmmKVBlocks& blocks) const {
  if (draft_partitions_.empty()) {
    return;
  }
  // A full-attention draft shares history IDs only. A hybrid draft also
  // follows the target's recurrent slot IDs in its own namespace.
  const size_t count = blocks.size();
  blocks.reserve(count * 2);
  for (size_t i = 0; i < count; ++i) {
    const auto& [partition, ids] = blocks[i];
    if (std::ranges::find(draft_partitions_, partition.ordinal) !=
        draft_partitions_.end()) {
      blocks.push_back({{CacheNamespace::SPEC_DRAFT, partition.ordinal}, ids});
    }
  }
}

bool VmmKVBlockPool::reserve(VmmKVBlocks blocks) {
  append_draft_blocks(blocks);
  std::vector<VmmKVBlocks> ranks(dp_rank_ + 1);
  ranks.back() = std::move(blocks);
  return allocator_.reserve_blocks(model_id_, std::move(ranks));
}

bool VmmKVBlockPool::map_growth(std::span<const Growth> growth) {
  VmmKVBlocks partitions;
  partitions.reserve(growth.size());
  for (const auto& entry : growth) {
    const VmmKVPartition partition{CacheNamespace::MAIN,
                                   entry.leaf.partition_id().ordinal};
    auto& ids = partitions.emplace_back(partition).block_ids;
    ids.reserve(entry.reservation.size());
    for (const Block& block : entry.reservation.blocks()) {
      ids.emplace_back(block.id());
    }
  }
  return reserve(std::move(partitions));
}

bool VmmKVBlockPool::reserve_growth(
    std::span<const Growth> growth,
    std::span<BlockManager* const> prefix_partitions) {
  if (map_growth(growth)) {
    return true;
  }
  // An elastic pool can run out of pages before it runs out of logical IDs.
  // Drop the unmapped handles first so evicted IDs are next on the free list.
  // A window may also borrow an expired ID that is already backed. Keep its
  // original position alive until the entire retry commits.
  bool reclaimed = false;
  for (const auto& [leaf, reservation, expired] : growth) {
    const size_t count = reservation.size();
    if (leaf.cache_retention() == CacheRetention::RECURRENT) {
      // An existing read slot must stay pinned. A checkpoint may free
      // backing pages without replacing the reserved private output ID.
      reclaimed |= leaf.evict_prefix_cache(count) != 0;
      continue;
    }
    const bool window = leaf.cache_retention() == CacheRetention::WINDOW;
    const bool can_reuse = window && reservation.recycled_positions().empty() &&
                           leaf.num_recyclable_window_blocks(expired, 1) != 0;
    if (!can_reuse && !leaf.num_blocks_in_prefix_cache()) {
      continue;
    }
    reservation = CacheGrowthReservation();
    reclaimed |= leaf.evict_prefix_cache(count) != 0;
    auto replacement =
        window
            ? leaf.reserve_window_blocks(
                  count, expired, BlockManager::WindowAllocation::REUSE_EXPIRED)
            : leaf.reserve_history_blocks(count);
    if (!replacement) {
      return false;
    }
    reclaimed |= !replacement->recycled_positions().empty();
    reservation = std::move(*replacement);
  }
  if (reclaimed && map_growth(growth)) {
    return true;
  }

  // Window and history cross page boundaries at different steps. An idle
  // prefix in a partition with no growth can be holding the only freeable
  // pages. Reclaim in batches because several IDs can share one page.
  for (auto* leaf : prefix_partitions) {
    if (std::ranges::any_of(growth, [leaf](const Growth& entry) {
          return &entry.leaf == leaf;
        })) {
      continue;
    }
    size_t remaining = leaf->num_blocks_in_prefix_cache();
    size_t batch = 1;
    while (remaining > 0) {
      const size_t evicted = leaf->evict_prefix_cache(batch);
      if (!evicted) {
        break;
      }
      if (map_growth(growth)) {
        return true;
      }
      remaining -= evicted;
      batch = std::min(remaining, batch * 2);
    }
  }
  return false;
}

void VmmKVBlockPool::release(VmmKVBlocks blocks) {
  append_draft_blocks(blocks);
  std::vector<VmmKVBlocks> ranks(dp_rank_ + 1);
  ranks.back() = std::move(blocks);
  CHECK(allocator_.release_blocks(model_id_, std::move(ranks)))
      << "Cannot recycle virtual cache with unconfirmed mappings";
}

template <typename Base>
VmmPartitionBlockManager<Base>::~VmmPartitionBlockManager() {
  // Destroy cache aliases while free() still dispatches to this leaf.
  batching_ = true;
  this->prefix_cache_.reset();
  release_mappings();
}

template <typename Base>
std::optional<CacheGrowthReservation> VmmPartitionBlockManager<
    Base>::reserve_history_blocks(size_t count, SlabPlacement* placement) {
  // Composite growth maps these IDs together with the other partitions.
  auto blocks = Base::allocate(count, placement);
  if (blocks.size() != count) {
    return std::nullopt;
  }
  return CacheGrowthReservation(std::move(blocks));
}

template <typename Base>
std::vector<Block> VmmPartitionBlockManager<Base>::allocate(
    size_t count,
    SlabPlacement* placement) {
  auto reservation = reserve_history_blocks(count, placement);
  if (!reservation || !count) {
    return {};
  }
  const VmmKVBlockPool::Growth growth{*this, *reservation};
  if (!this->options_.virtual_block_pool()->reserve_growth({&growth, 1})) {
    return {};
  }
  return std::move(*reservation).take_blocks();
}

template <typename Base>
void VmmPartitionBlockManager<Base>::free(int32_t block_id) {
  retired_.emplace_back(block_id);
  if (!batching_) {
    release_mappings();
  }
}

template <typename Base>
void VmmPartitionBlockManager<Base>::release(std::span<Block> blocks) {
  // Collect final references during a bulk drop to avoid one RPC per block.
  batching_ = true;
  Base::release(blocks);
  batching_ = false;
  release_mappings();
}

template <typename Base>
size_t VmmPartitionBlockManager<Base>::evict_prefix_cache(size_t count) {
  batching_ = true;
  const size_t evicted = Base::evict_prefix_cache(count);
  batching_ = false;
  release_mappings();
  return evicted;
}

template <typename Base>
void VmmPartitionBlockManager<Base>::release_mappings() {
  if (retired_.empty()) {
    return;
  }
  const VmmKVPartition partition{CacheNamespace::MAIN,
                                 this->partition_id().ordinal};
  VmmKVBlocks blocks;
  blocks.emplace_back(partition, retired_);
  this->options_.virtual_block_pool()->release(std::move(blocks));
  for (const int32_t id : retired_) {
    Base::free(id);
  }
  retired_.clear();
}

template class VmmPartitionBlockManager<BlockManagerImpl>;
template class VmmPartitionBlockManager<LinearStateBlockManager>;
template class VmmPartitionBlockManager<SlidingWindowBlockManager>;

}  // namespace xllm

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

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block_manager_impl.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"

namespace xllm {

// All cache partitions on a rank grow in one transaction. A block
// is identified by both its partition and its ID within that partition.
class VmmKVBlockPool final {
 public:
  VmmKVBlockPool(VmmKVPageAllocator& allocator,
                 std::string model_id,
                 int32_t dp_rank,
                 std::vector<uint32_t> draft_partitions)
      : allocator_(allocator),
        model_id_(std::move(model_id)),
        dp_rank_(dp_rank),
        draft_partitions_(std::move(draft_partitions)) {}
  ~VmmKVBlockPool();
  VmmKVBlockPool(const VmmKVBlockPool&) = delete;
  VmmKVBlockPool& operator=(const VmmKVBlockPool&) = delete;

  struct Growth {
    BlockManager& leaf;
    CacheGrowthReservation& reservation;
    Slice<Block> expired = {};
  };

  void reserve_padding(VmmKVBlocks padding);
  // Attempt one atomic mapping without evicting cached prefixes.
  bool map_growth(std::span<const Growth> growth);
  bool reserve_growth(std::span<const Growth> growth,
                      std::span<BlockManager* const> prefix_partitions = {});
  void release(VmmKVBlocks blocks);

 private:
  void append_draft_blocks(VmmKVBlocks& blocks) const;
  bool reserve(VmmKVBlocks blocks);

  VmmKVPageAllocator& allocator_;
  const std::string model_id_;
  const int32_t dp_rank_;
  const std::vector<uint32_t> draft_partitions_;
  VmmKVBlocks padding_;
};

// The underlying manager retains its own recycling rules.
// The final alias retires the worker mapping before the ID can be reused.
template <typename Base>
class VmmPartitionBlockManager final : public Base {
 public:
  explicit VmmPartitionBlockManager(const BlockManager::Options& options)
      : Base(options) {}
  ~VmmPartitionBlockManager() override;

  std::vector<Block> allocate(size_t count,
                              SlabPlacement* placement = nullptr) override;
  std::optional<CacheGrowthReservation> reserve_history_blocks(
      size_t count,
      SlabPlacement* placement = nullptr) override;
  void free(int32_t block_id) override;
  void release(std::span<Block> blocks) override;
  size_t evict_prefix_cache(size_t count) override;

 private:
  void release_mappings();

  bool batching_ = false;
  std::vector<int32_t> retired_;
};

}  // namespace xllm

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

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/macros.h"
#include "core/kv_cache/block/block_manager.h"
#include "core/kv_cache/block/virtual_kv_page_state.h"
#include "core/kv_cache/prefix/prefix_cache.h"
#include "core/kv_cache/storage/vmm_kv_page_allocator.h"

namespace xllm {

/**
 * VmmKVBlockManager is a BlockManager implementation that uses
 * virtual memory management (VMM) for KV cache allocation.
 *
 * This implementation follows the kvcached KVCacheManager design:
 * - Pages: Large memory chunks (e.g., 2MB) that are mapped/unmapped to physical
 * memory
 * - Blocks: Smaller units within pages that are allocated to store KV cache
 * data
 *
 * Key features:
 * - Uses an injected VmmKVPageAllocator for physical page management
 * - Maps blocks to virtual pages
 * - Supports reserved blocks for pre-allocation
 * - Retains shared prefix blocks until LRU eviction releases their pages
 */
class VmmKVBlockManager final : public BlockManager {
 public:
  explicit VmmKVBlockManager(const Options& options,
                             VmmKVPageAllocator& page_allocator,
                             int64_t num_layers,
                             size_t block_mem_size,
                             size_t page_size,
                             int32_t dp_rank = 0,
                             const std::string& model_id = "");
  ~VmmKVBlockManager() override;

  // Allocate num_blocks blocks
  std::vector<Block> allocate(size_t num_blocks) override;

  // Deallocate blocks
  void deallocate(const Slice<Block>& blocks) override;
  void release(std::span<Block> blocks) override;

  // Flat incremental growth: allocate ceil(num_tokens/block_size) - held blocks
  // (physical allocate() maps VMM pages) and return them; the
  // CompositeBlockManager commits them under BlockType::KV. std::nullopt on
  // shortage. This manager derives from BlockManager (the pure interface), not
  // BlockManagerImpl (whose pool is a free list, not VMM pages), so it
  // implements this directly.
  std::optional<CacheGrowthReservation> reserve_for_sequence(
      Sequence* seq,
      const KVCacheState& kv_state,
      size_t num_tokens) override;

  // Match shared prefix blocks without changing their virtual addresses.
  std::vector<Block> allocate_shared(
      const Slice<int32_t>& token_ids,
      const Slice<Block>& existed_shared_blocks = {},
      const MMData& mm_data = MMData(),
      const Slice<XXH3Key>& block_hashes = {}) override;

  // Retain completed prefix blocks.
  void cache(const Slice<int32_t>& token_ids,
             std::vector<Block>& blocks,
             size_t existed_shared_blocks_num = 0,
             const MMData& mm_data = MMData(),
             const Slice<XXH3Key>& block_hashes = {}) override;
  void cache(const std::vector<Block>& blocks) override;

  size_t num_blocks_in_prefix_cache() const override;

  // Get number of free blocks
  size_t num_free_blocks() const override;

  // Get number of used blocks
  size_t num_used_blocks() const override;

  // Get KV cache utilization
  double kv_cache_utilization() const override;

  // Free a single block by id
  void free(int32_t block_id) override;

  // Allocate a single block
  Block allocate() override;

  // Get total number of blocks
  size_t num_total_blocks() const override;
  size_t admission_capacity() const override;
  CacheBlockCapacity capacity_snapshot() const override;

  // Get available size (free blocks that can be allocated)
  size_t available_size() const;

  // Try to reserve blocks for future allocation
  bool try_to_reserve(size_t need_size);

  // Free all reserved blocks
  void free_reserved();

  // Trim unused reserved pages
  void trim();

  // Get mapped memory size in bytes
  size_t get_mapped_memory_size() const;

  // Reserve padding block for padding tokens.
  // Should be called after KV tensors are created.
  void reserve_virtual_memory_padding_blocks() override;

 private:
  DISALLOW_COPY_AND_ASSIGN(VmmKVBlockManager);

  // Internal allocation
  std::vector<int32_t> alloc_internal(size_t need_size);

  // Free blocks by their indices
  void free_blocks(const std::vector<int32_t>& indices);

  // Get number of allocated blocks
  size_t get_num_allocated_blocks() const;

  // Advisory allocator capacity; call without mtx_ held.
  size_t unallocated_block_capacity() const;

 private:
  // Non-owning; the runtime keeps the allocator alive until all blocks and
  // cache managers have been destroyed.
  VmmKVPageAllocator& page_allocator_;

  // Model ID (from options_.model_id())
  std::string model_id_;

  // Data parallel rank
  int32_t dp_rank_;

  // Number of layers
  int64_t num_layers_;

  // Page size
  size_t page_size_;

  // Block memory size in bytes
  size_t block_mem_size_;

  // Number of available blocks in avail_pages
  std::atomic<size_t> num_avail_blocks_;

  // Pages with free blocks (page_id -> VirtualKVPageState)
  std::unordered_map<int64_t, std::unique_ptr<VirtualKVPageState>> avail_pages_;

  // Pages that are fully allocated (page_id -> VirtualKVPageState)
  std::unordered_map<int64_t, std::unique_ptr<VirtualKVPageState>> full_pages_;

  // Reserved blocks for pre-allocation
  std::vector<int32_t> reserved_blocks_;

  // Padding block id (block 0, reserved for padding)
  std::optional<int32_t> padding_block_;

  // Logically released blocks remain mapped while the prefix cache owns them.
  // Exclude them from active usage so admission can reach the eviction path.
  std::unordered_set<int32_t> inactive_blocks_;

  std::unique_ptr<PrefixCache> prefix_cache_;

  // Acquire before mtx_: eviction destroys Blocks and re-enters free().
  mutable std::mutex prefix_cache_mtx_;

  // Mutex for thread safety
  mutable std::mutex mtx_;
};

}  // namespace xllm

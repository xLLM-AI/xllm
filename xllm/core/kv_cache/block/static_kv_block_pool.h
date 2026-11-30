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

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

class StaticKVLayout;
class SharedSlabAllocator;

// Owns stable logical IDs, row mappings, lease epochs, and active-block
// accounting. SharedSlabAllocator owns physical placement and occupancy.
// One mutex serializes physical allocation and logical mapping publication.
// The legacy constructor retains coarse slots for existing callers.
class StaticKVBlockPool final {
 public:
  StaticKVBlockPool(uint32_t num_slots, uint32_t linear_state_slots);
  StaticKVBlockPool(uint32_t logical_capacity, const StaticKVLayout& layout);

  ~StaticKVBlockPool();

  // The optional non-owning request identity affects placement only.
  std::vector<int32_t> allocate(size_t num_blocks,
                                BlockType type,
                                const void* placement_hint = nullptr);
  void release(int32_t block_id, BlockType type);
  void mark_active(int32_t block_id, BlockType type);
  void mark_inactive(int32_t block_id, BlockType type);

  // Physical slots of a recurrent state in Linear group order. Negative ids
  // stay sentinels in every group.
  void append_linear_state_slots(int32_t state_id,
                                 std::vector<int32_t>* slots) const;
  // Full-layer order; KEY and VALUE use the same row through adjacent views.
  void append_full_block_rows(
      int32_t block_id,
      std::vector<int32_t>* rows,
      std::vector<uint64_t>* lease_epochs = nullptr) const;
  // Linear-layer order: Conv row, then the first SSM checkpoint row.
  void append_linear_state_rows(int32_t state_id,
                                std::vector<int32_t>* rows) const;
  // Append [logical id, physical rows...] only for newer allocations. The
  // caller owns consumer epochs; reading mappings never consumes pool state.
  void append_changed_rows(BlockType type,
                           Slice<Block> blocks,
                           const std::vector<uint64_t>& known_epochs,
                           std::vector<int32_t>* rows,
                           std::vector<uint64_t>* epochs) const;

  size_t num_slots() const;
  // In slab mode these resource-accounting methods return payload bytes.
  size_t num_total_slots() const;
  size_t num_free_slots() const;
  size_t num_used_slots() const;
  size_t slots_per_block(BlockType type) const;
  size_t num_free_blocks(BlockType type) const;
  // Scores distinct cache-only candidates without changing ownership.
  size_t reclaimable_slab_count(BlockType type,
                                const std::vector<int32_t>& block_ids) const;
  bool uses_slabs() const { return slab_allocator_ != nullptr; }
  // Final page relative to every Full layer's fixed cache base.
  int32_t final_full_page(int32_t logical_id) const;
  void append_final_full_pages(Slice<Block> blocks,
                               std::vector<int32_t>* pages) const;
  int32_t scratch_full_page() const { return 0; }
  int32_t full_read_padding_page() const;

 private:
  friend class StaticKVBlockPoolTestPeer;

  size_t block_type_index(BlockType type) const;
  std::vector<int32_t> allocate_slab_blocks(size_t num_blocks,
                                            BlockType type,
                                            const void* placement_hint);
  void append_rows(int32_t block_id,
                   BlockType type,
                   std::vector<int32_t>* rows,
                   std::vector<uint64_t>* lease_epochs = nullptr) const;

  void release_slot(int32_t slot);

  mutable std::mutex mutex_;
  std::vector<int32_t> free_slots_;
  // Block type owning each slot, or -1 when free.
  std::vector<int32_t> owners_;
  // Indexed by block id; accounts the whole block once.
  std::vector<uint8_t> active_;
  // Row per recurrent state id: [num_slots, linear_state_slots].
  std::vector<int32_t> linear_state_slots_;
  size_t slots_per_linear_state_;
  size_t num_used_slots_ = 0;

  uint32_t logical_capacity_ = 0;
  int32_t full_read_padding_page_ = 0;
  std::unique_ptr<SharedSlabAllocator> slab_allocator_;
  std::array<std::vector<int32_t>, 2> free_ids_;
  // 0 is free, 1 is owned by prefix cache, and 2 is active.
  std::array<std::vector<uint8_t>, 2> logical_states_;
  std::array<std::vector<int32_t>, 2> physical_rows_;
  // Full logical ID allocation epochs survive physical row and type reuse.
  std::vector<uint64_t> full_block_lease_epochs_;
  std::vector<uint64_t> linear_state_lease_epochs_;
  std::array<std::vector<const void*>, 2> placement_hints_;
};

}  // namespace xllm

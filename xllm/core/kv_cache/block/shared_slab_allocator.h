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
#include <unordered_map>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

class StaticKVLayout;

// Places Full K/V pairs and Conv/SSM objects in shared, retypable slabs.
// Owns physical occupancy and request affinity, without logical block IDs or
// active/cache-only state. The owning block pool serializes all access.
class SharedSlabAllocator final {
 public:
  explicit SharedSlabAllocator(const StaticKVLayout& layout);
  SharedSlabAllocator(const SharedSlabAllocator&) = delete;
  SharedSlabAllocator& operator=(const SharedSlabAllocator&) = delete;

  // Returns packed objects for every block, or rolls the whole batch back.
  // KV: one row. Linear: Conv/SSM pairs for each independently placed layer.
  std::vector<int32_t> allocate(size_t num_blocks,
                                BlockType type,
                                const void* placement_hint);
  // block_rows is a published mapping of rows_per_block(type) entries.
  void release(BlockType type,
               const int32_t* block_rows,
               const void* placement_hint);
  void write_block_rows(BlockType type,
                        const int32_t* object_rows,
                        int32_t* block_rows) const;
  size_t objects_per_block(BlockType type) const;
  size_t rows_per_block(BlockType type) const;
  size_t bytes_per_block(BlockType type) const;
  size_t num_total_bytes() const;
  // Unowned payload bytes; typed fragmentation can still prevent allocation.
  size_t num_free_bytes() const;
  size_t num_free_blocks(BlockType type, size_t limit) const;
  // The caller selects distinct cache-only blocks; this scores their physical
  // occupancy without changing placement or ownership.
  size_t reclaimable_slab_count(
      BlockType type,
      const std::vector<const int32_t*>& block_rows) const;

 private:
  friend class StaticKVBlockPoolTestPeer;

  enum class SlabType : uint8_t { KV = 0, CONV = 1, SSM = 2, FREE = 3 };

  struct SlabAffinity {
    uint32_t slab_id = 0;
    uint64_t generation = 0;
  };

  struct RequestPlacement {
    std::array<SlabAffinity, 3> recent_slabs;
    size_t owned_blocks = 0;
  };

  struct Slab {
    SlabType type = SlabType::FREE;
    size_t live_objects = 0;
    size_t available_index = 0;
    uint64_t generation = 0;
    std::vector<uint32_t> free_objects;
  };

  size_t object_bytes(SlabType type) const;
  size_t object_row_bytes(SlabType type) const;
  size_t available_objects(SlabType type) const;
  size_t object_capacity(SlabType type) const;
  uint32_t slab_for_row(int32_t row, SlabType type) const;
  int32_t object_row(uint32_t slab_id,
                     uint32_t object,
                     SlabType type,
                     size_t bank = 0) const;
  int32_t mirrored_row(int32_t row, SlabType type, size_t bank) const;
  int32_t allocate_object(SlabType type, RequestPlacement* placement);
  void release_object(int32_t row, SlabType type);
  void remove_available_slab(uint32_t slab_id);

  size_t slab_bytes_ = 0;
  size_t slice_bytes_ = 0;
  size_t bank_bytes_ = 0;
  size_t bank_count_ = 0;
  size_t full_layers_per_bank_ = 0;
  size_t linear_layers_per_bank_ = 0;
  size_t linear_objects_per_state_ = 0;
  bool independent_linear_objects_ = false;
  std::array<size_t, 3> object_capacities_{};
  size_t num_reserved_slabs_ = 0;
  size_t full_row_bytes_ = 0;
  size_t conv_row_bytes_ = 0;
  size_t ssm_row_bytes_ = 0;
  size_t checkpoint_stride_ = 0;
  size_t full_layers_ = 0;
  size_t linear_layers_ = 0;
  size_t owned_bytes_ = 0;
  std::vector<Slab> slabs_;
  std::vector<uint32_t> free_slabs_;
  std::array<std::vector<uint32_t>, 3> available_slabs_;
  std::array<size_t, 3> available_object_counts_{};
  std::unordered_map<const void*, RequestPlacement> request_placements_;
};

}  // namespace xllm

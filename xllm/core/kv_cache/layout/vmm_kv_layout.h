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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/kv_cache_tensor_role.h"
#include "core/kv_cache/layout/vmm_kv_page_layout.h"

namespace xllm {

class KVCacheCapacity;

// A speculative pair shares a block ID space. Grouped attention maps each
// window with its compressor state and each history at its own token stride.
class VmmKVLayout final {
 public:
  explicit VmmKVLayout(const KVCacheCapacity& capacity);

  static CachePlacement placement(KVCacheTensorRole role);

  void append(VmmKVLayout layout);

  // Packed, grouped and recurrent caches map each physical row by block ID.
  bool uses_block_mapping() const { return !history_.empty(); }
  bool has_recurrent_state() const { return !recurrent_.empty(); }
  const std::vector<uint32_t>& draft_partitions() const {
    return draft_partitions_;
  }

  size_t block_capacity(size_t physical_page_budget, size_t page_size) const;

  // Minimum footprint for a partition, including its padding block.
  size_t partition_pages(uint32_t ordinal,
                         size_t live_blocks,
                         size_t page_size) const;

  // Only flat K/V tensors share a logical page boundary.
  VmmKVPageLayout page_layout(size_t page_size) const;
  size_t physical_pages(size_t page_size) const;
  void validate_pd_page_size(size_t page_size) const;

 private:
  class PartitionTensor final {
   public:
    uint32_t ordinal;
    size_t block_bytes;
    size_t layers;
    size_t blocks_per_unit = 1;

    size_t pages(size_t blocks, size_t page_size) const;
  };

  std::vector<PartitionTensor> recurrent_;
  std::vector<uint32_t> draft_partitions_;
  uint32_t history_ordinal_ = 0;
  size_t window_blocks_ = 0;
  std::vector<PartitionTensor> windows_;
  // A grouped unit spans one block of the coarsest history.
  std::vector<PartitionTensor> history_;
  size_t blocks_per_unit_ = 1;
  std::vector<size_t> tensor_block_bytes_;
  std::vector<size_t> tensor_counts_;
};

}  // namespace xllm

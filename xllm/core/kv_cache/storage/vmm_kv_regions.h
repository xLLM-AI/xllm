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

#include <torch/types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/allocator/virtual_memory/mapped_virtual_memory_region.h"
#include "core/kv_cache/layout/kv_cache_tensor_role.h"
#include "core/kv_cache/layout/vmm_kv_offsets.h"

namespace xllm {

class VmmKVRegistry;

// Physical tensor storage for one partition. The registry serializes mapping
// changes and keeps the owner-layer table fixed once mapping begins.
class VmmKVRegions final {
 public:
  VmmKVRegions() = default;
  ~VmmKVRegions() = default;

  VmmKVRegions(const VmmKVRegions&) = delete;
  VmmKVRegions& operator=(const VmmKVRegions&) = delete;
  VmmKVRegions(VmmKVRegions&&) noexcept = default;
  VmmKVRegions& operator=(VmmKVRegions&&) noexcept = default;

  std::vector<torch::Tensor> create_tensors(
      KVCacheTensorRole role,
      const std::vector<int64_t>& dims,
      torch::ScalarType dtype,
      int64_t num_layers,
      const torch::Device& device,
      size_t page_size,
      const std::vector<bool>& layer_owned);

  // Each role's block must fit one physical page and divide its page size.
  // Returns nullopt if any required role is invalid or unmapped.
  std::optional<VmmKVBlockGlobalOffsets> get_global_offsets_for_block(
      int64_t layer_id,
      int64_t block_id) const;

  // Returns pool-relative offsets, or {UINT64_MAX, UINT64_MAX} on failure.
  std::pair<uint64_t, uint64_t> get_global_offsets_for_block(
      int64_t layer_id,
      int64_t block_id,
      size_t block_size) const;

  int64_t num_layers() const { return num_layers_; }

 private:
  friend class VmmKVRegistry;

  enum class MappingUnit { NONE, PAGE, BLOCK };
  enum class Operation { MAP, UNMAP };

  using PageTarget = std::pair<MappedVirtualMemoryRegion*, offset_t>;
  struct TensorRegions {
    KVCacheTensorRole role = KVCacheTensorRole::INVALID;
    size_t block_bytes = 0;
    std::vector<std::unique_ptr<MappedVirtualMemoryRegion>> layers;
    size_t owners = 0;
    // Every owner layer covers the same block IDs, so page references are
    // counted once per allocation row, independently of the number of layers.
    std::unordered_map<size_t, size_t> page_refs;
  };

  struct PageChange {
    TensorRegions* storage;
    size_t page;
    size_t references;
  };

  // Expand a range across its owner layers only after the budget is reserved.
  struct PageRange {
    const TensorRegions* storage;
    size_t begin;
    size_t end;
  };

  struct BlockChanges {
    std::vector<int32_t> block_ids;
    std::vector<PageChange> pages;
    std::vector<PageRange> ranges;
  };

  bool prepare_blocks(BlockChanges& changes,
                      Operation operation,
                      bool require_change);
  void commit_blocks(const BlockChanges& changes, Operation operation);
  bool enqueue_initialization(const BlockChanges& changes) const;
  void collect_block_pages(TensorRegions& storage,
                           BlockChanges& changes,
                           Operation operation) const;
  void append_pages(const TensorRegions& storage,
                    size_t begin,
                    size_t end,
                    std::vector<PageTarget>& targets) const;
  bool mapping_started() const { return mapping_unit_ != MappingUnit::NONE; }
  TensorRegions& tensor_regions(KVCacheTensorRole role);

  bool append_partition_ranges(int32_t group_id,
                               const std::vector<uint64_t>& block_ids,
                               std::vector<PinnedKVTensor>& tensors,
                               std::vector<page_id_t>& pages) const;

  std::optional<PinnedKVBlocks> pin_blocks(
      const std::vector<uint64_t>& block_ids) const;

  bool collect_page_targets(const std::vector<offset_t>& offsets,
                            size_t common_block_bytes,
                            std::vector<PageTarget>& targets) const;
  size_t mapping_block_bytes() const;

  bool packed_mla_ = false;
  TensorRegions keys_;
  TensorRegions values_;
  TensorRegions indices_;
  TensorRegions index_scales_;
  TensorRegions window_;
  TensorRegions conv_;
  TensorRegions ssm_;
  // C4 and C128 use the same state roles with different widths and owners.
  std::vector<TensorRegions> compressor_states_;
  MappingUnit mapping_unit_ = MappingUnit::NONE;
  std::unordered_set<int64_t> mapped_blocks_;
  size_t num_blocks_ = 0;
  size_t page_size_ = 0;
  int64_t num_layers_ = 0;
};

}  // namespace xllm

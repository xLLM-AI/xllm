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

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/kv_cache_tensor_role.h"
#include "core/kv_cache/storage/kv_cache_mapping_plan.h"
#include "core/kv_cache/storage/vmm_kv_regions.h"

namespace xllm {

struct KVTransferMapping;

// Owns and synchronizes worker-local model KV mappings. The runtime supplies
// device/page geometry and must stop all tensor users before erasing mappings.
class VmmKVRegistry final {
 public:
  void init(const torch::Device& device, size_t page_size);

  std::vector<torch::Tensor> create_tensors(
      const std::string& model_id,
      VmmKVPartition partition,
      KVCacheTensorRole role,
      const std::vector<int64_t>& dims,
      torch::ScalarType dtype,
      int64_t num_layers,
      const std::vector<bool>& layer_owned,
      CachePacking packing = CachePacking::PLAIN,
      BlockType pool = BlockType::KV);

  std::vector<torch::Tensor> create_k_tensors(
      const std::string& model_id,
      const std::vector<int64_t>& dims,
      torch::ScalarType dtype,
      int64_t num_layers,
      const std::vector<bool>& layer_owned = {});
  std::vector<torch::Tensor> create_v_tensors(
      const std::string& model_id,
      const std::vector<int64_t>& dims,
      torch::ScalarType dtype,
      int64_t num_layers,
      const std::vector<bool>& layer_owned = {});
  std::vector<torch::Tensor> create_index_tensors(
      const std::string& model_id,
      const std::vector<int64_t>& dims,
      torch::ScalarType dtype,
      int64_t num_layers,
      const std::vector<bool>& layer_owned = {});

  // Bind before mapping any member. All members share logical block IDs and
  // are mapped in one physical-page reservation; transfer queries remain local
  // to each member. The group ID must also be one of its members.
  bool bind_mapping_group(const std::string& group_id,
                          std::vector<std::string> member_ids);

  // A model-only request addresses its sole partition, including an MTP
  // draft registered under its own model ID.
  bool can_prepare_mapping(
      const std::string& model_id,
      const std::vector<offset_t>& offsets,
      std::optional<VmmKVPartition> partition = std::nullopt) const;
  bool map(const std::string& model_id,
           const std::vector<offset_t>& offsets,
           std::optional<VmmKVPartition> partition = std::nullopt);
  bool unmap(const std::string& model_id,
             const std::vector<offset_t>& offsets,
             std::optional<VmmKVPartition> partition = std::nullopt);
  // Block IDs are partition-local. Repeated IDs do not acquire an extra
  // reference. A partition uses either block IDs or logical page offsets.
  bool map_blocks(const std::string& model_id,
                  VmmKVPartition partition,
                  std::vector<int32_t> block_ids);
  bool unmap_blocks(const std::string& model_id,
                    VmmKVPartition partition,
                    std::vector<int32_t> block_ids);

  // A batch must own every block it adds so rollback cannot release an older
  // mapping. Repeated IDs within the batch still represent one block.
  // Bound groups accept the group model's logical partitions only. Unbound
  // models address each (namespace, ordinal) independently.
  std::optional<size_t> count_missing_pages(const std::string& model_id,
                                            VmmKVBlocks blocks) const;
  bool map_block_batch(const std::string& model_id,
                       VmmKVBlocks blocks,
                       size_t expected_pages);
  // Reject stale releases before changing any partition. Only the last
  // reference to a shared page returns physical capacity.
  std::optional<size_t> unmap_block_batch(const std::string& model_id,
                                          VmmKVBlocks blocks);

  std::optional<int64_t> num_layers(
      const std::string& model_id,
      std::optional<VmmKVPartition> partition = std::nullopt) const;

  // Resolve all roles and pin the corresponding shared-arena pages while
  // holding the same lock that serializes model mapping changes.
  std::optional<PinnedKVBlocks> pin_blocks(
      const std::string& model_id,
      const std::vector<uint64_t>& block_ids) const;

  std::optional<PinnedKVPartitions> pin_partitions(
      const std::string& model_id,
      const std::vector<KVTransferMapping>& mappings) const;

  std::optional<VmmKVBlockGlobalOffsets> get_global_offsets_for_block(
      const std::string& model_id,
      int64_t layer_id,
      int64_t block_id,
      std::optional<VmmKVPartition> partition = std::nullopt) const;

  // Returns offsets relative to the shared physical-page mapping, or
  // {UINT64_MAX, UINT64_MAX} when the model/block has no valid mapping.
  std::pair<uint64_t, uint64_t> get_global_offsets_for_block(
      const std::string& model_id,
      int64_t layer_id,
      int64_t block_id,
      size_t block_size) const;

  // Erasing a group member releases the complete mapping group.
  void erase(const std::string& model_id);
  void clear();

 private:
  struct PartitionRegions {
    VmmKVPartition partition;
    // Table ordinals depend on which pools exist. PD identifies the pool.
    BlockType pool;
    std::unique_ptr<VmmKVRegions> regions;
  };

  struct MappingGroup {
    std::vector<std::string> members;
    // Empty for flat page groups. Each logical ordinal addresses all its
    // physical owners. Binding freezes their storage until the group is erased.
    std::unordered_map<uint32_t, std::vector<VmmKVRegions*>> block_partitions;
  };

  using Operation = VmmKVRegions::Operation;
  struct PartitionUpdate {
    VmmKVRegions* regions;
    VmmKVRegions::BlockChanges changes;
  };
  struct BlockBatch {
    std::vector<PartitionUpdate> partitions;
    size_t physical_pages = 0;
  };

  std::optional<BlockBatch> prepare_block_batch(const std::string& model_id,
                                                VmmKVBlocks blocks,
                                                Operation operation,
                                                bool require_change) const;
  std::optional<size_t> update_blocks(
      const std::string& model_id,
      VmmKVBlocks blocks,
      Operation operation,
      bool require_change,
      std::optional<size_t> expected_pages = std::nullopt);

  VmmKVRegions* find_regions(
      const std::string& model_id,
      std::optional<VmmKVPartition> partition = std::nullopt) const;

  bool collect_page_targets(
      const std::string& model_id,
      std::optional<VmmKVPartition> partition,
      const std::vector<offset_t>& offsets,
      std::vector<std::pair<MappedVirtualMemoryRegion*, offset_t>>& targets)
      const;

  std::unique_lock<std::mutex> lock_model(const std::string& model_id) const;

  mutable std::mutex mutex_;
  mutable std::condition_variable initialization_done_;
  // A group maps under its group ID. All of its members share the same wait.
  std::unordered_set<std::string> initializing_;
  bool initialized_ = false;
  torch::Device device_{torch::kCPU};
  size_t page_size_ = 0;
  std::unordered_map<std::string, std::vector<PartitionRegions>> regions_;
  std::unordered_map<std::string, MappingGroup> mapping_groups_;
  std::unordered_map<std::string, std::string> member_groups_;
};

}  // namespace xllm

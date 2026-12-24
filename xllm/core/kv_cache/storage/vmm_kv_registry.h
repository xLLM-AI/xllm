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
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/kv_cache_tensor_role.h"
#include "core/kv_cache/storage/vmm_kv_regions.h"

namespace xllm {

// Local to a registry model ID. Target and draft may use the same ordinals.
struct VmmKVPartition {
  CacheNamespace cache_namespace = CacheNamespace::MAIN;
  uint32_t ordinal = 0;
};

inline bool operator==(const VmmKVPartition& lhs, const VmmKVPartition& rhs) {
  return lhs.cache_namespace == rhs.cache_namespace &&
         lhs.ordinal == rhs.ordinal;
}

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
      const std::vector<bool>& layer_owned);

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
  std::optional<int64_t> num_layers(
      const std::string& model_id,
      std::optional<VmmKVPartition> partition = std::nullopt) const;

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
    VmmKVRegions regions;
  };

  const VmmKVRegions* find_regions(
      const std::string& model_id,
      std::optional<VmmKVPartition> partition = std::nullopt) const;

  bool collect_page_targets(
      const std::string& model_id,
      std::optional<VmmKVPartition> partition,
      const std::vector<offset_t>& offsets,
      std::vector<std::pair<MappedVirtualMemoryRegion*, offset_t>>& targets)
      const;
  void mark_mapping_started(const std::string& model_id);

  mutable std::mutex mutex_;
  bool initialized_ = false;
  torch::Device device_{torch::kCPU};
  size_t page_size_ = 0;
  std::unordered_map<std::string, std::vector<PartitionRegions>> regions_;
  std::unordered_map<std::string, std::vector<std::string>> mapping_groups_;
  std::unordered_map<std::string, std::string> member_groups_;
  std::unordered_set<std::string> mapping_started_;
};

}  // namespace xllm

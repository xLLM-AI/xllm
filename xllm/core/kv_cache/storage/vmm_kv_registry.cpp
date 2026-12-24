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

#include "core/kv_cache/storage/vmm_kv_registry.h"

#include <glog/logging.h>

#include <algorithm>
#include <numeric>
#include <unordered_set>

namespace xllm {

void VmmKVRegistry::init(const torch::Device& device, size_t page_size) {
  CHECK_GT(page_size, 0);
  std::lock_guard<std::mutex> lock(mutex_);
  if (initialized_) {
    CHECK_EQ(device_, device) << "KV cache registry device mismatch";
    CHECK_EQ(page_size_, page_size) << "KV cache registry page size mismatch";
    return;
  }
  device_ = device;
  page_size_ = page_size;
  initialized_ = true;
}

std::vector<torch::Tensor> VmmKVRegistry::create_tensors(
    const std::string& model_id,
    VmmKVPartition partition,
    KVCacheTensorRole role,
    const std::vector<int64_t>& dims,
    torch::ScalarType dtype,
    int64_t num_layers,
    const std::vector<bool>& layer_owned) {
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK(initialized_) << "KV cache registry is not initialized";
  CHECK(!model_id.empty());
  auto& partitions = regions_[model_id];
  CHECK(!member_groups_.contains(model_id) &&
        std::ranges::none_of(
            partitions,
            [](const auto& entry) { return entry.regions->mapping_started(); }))
      << "Cannot change virtual cache storage after binding or mapping";
  const auto it =
      std::ranges::find(partitions, partition, &PartitionRegions::partition);
  auto& regions =
      it == partitions.end()
          ? partitions.emplace_back(partition, std::make_unique<VmmKVRegions>())
                .regions
          : it->regions;
  return regions->create_tensors(
      role, dims, dtype, num_layers, device_, page_size_, layer_owned);
}

std::vector<torch::Tensor> VmmKVRegistry::create_k_tensors(
    const std::string& model_id,
    const std::vector<int64_t>& dims,
    torch::ScalarType dtype,
    int64_t num_layers,
    const std::vector<bool>& layer_owned) {
  return create_tensors(model_id,
                        {},
                        KVCacheTensorRole::KEY,
                        dims,
                        dtype,
                        num_layers,
                        layer_owned);
}

std::vector<torch::Tensor> VmmKVRegistry::create_v_tensors(
    const std::string& model_id,
    const std::vector<int64_t>& dims,
    torch::ScalarType dtype,
    int64_t num_layers,
    const std::vector<bool>& layer_owned) {
  return create_tensors(model_id,
                        {},
                        KVCacheTensorRole::VALUE,
                        dims,
                        dtype,
                        num_layers,
                        layer_owned);
}

std::vector<torch::Tensor> VmmKVRegistry::create_index_tensors(
    const std::string& model_id,
    const std::vector<int64_t>& dims,
    torch::ScalarType dtype,
    int64_t num_layers,
    const std::vector<bool>& layer_owned) {
  CHECK_EQ(dtype, torch::kBFloat16)
      << "Virtual memory INDEX cache supports only BF16 tensors";
  return create_tensors(model_id,
                        {},
                        KVCacheTensorRole::INDEX,
                        dims,
                        dtype,
                        num_layers,
                        layer_owned);
}

VmmKVRegions* VmmKVRegistry::find_regions(
    const std::string& model_id,
    std::optional<VmmKVPartition> partition) const {
  const auto it = regions_.find(model_id);
  if (it == regions_.end()) {
    return nullptr;
  }
  const auto& partitions = it->second;
  if (!partition) {
    return partitions.size() == 1 ? partitions.front().regions.get() : nullptr;
  }
  const auto match =
      std::ranges::find(partitions, *partition, &PartitionRegions::partition);
  return match == partitions.end() ? nullptr : match->regions.get();
}

bool VmmKVRegistry::bind_mapping_group(const std::string& group_id,
                                       std::vector<std::string> member_ids) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (member_ids.empty() ||
      std::find(member_ids.begin(), member_ids.end(), group_id) ==
          member_ids.end()) {
    LOG(ERROR) << "KV mapping group must contain its group ID";
    return false;
  }
  std::sort(member_ids.begin(), member_ids.end());
  if (std::adjacent_find(member_ids.begin(), member_ids.end()) !=
      member_ids.end()) {
    LOG(ERROR) << "KV mapping group contains duplicate members";
    return false;
  }
  const auto group = mapping_groups_.find(group_id);
  if (group != mapping_groups_.end()) {
    return group->second == member_ids;
  }
  for (const std::string& member_id : member_ids) {
    const auto* member = find_regions(member_id);
    if (!member || member->mapping_block_bytes() == 0 ||
        member->mapping_started() || member_groups_.count(member_id) != 0) {
      LOG(ERROR) << "KV mapping group member is unavailable: " << member_id;
      return false;
    }
  }
  for (const std::string& member_id : member_ids) {
    member_groups_.emplace(member_id, group_id);
  }
  mapping_groups_.emplace(group_id, std::move(member_ids));
  return true;
}

bool VmmKVRegistry::collect_page_targets(
    const std::string& model_id,
    std::optional<VmmKVPartition> partition,
    const std::vector<offset_t>& offsets,
    std::vector<std::pair<MappedVirtualMemoryRegion*, offset_t>>& targets)
    const {
  const auto* regions = find_regions(model_id, partition);
  if (!regions) {
    LOG(ERROR) << "Missing or ambiguous KV cache partition for " << model_id;
    return false;
  }
  const auto membership = member_groups_.find(model_id);
  if (membership == member_groups_.end()) {
    return regions->collect_page_targets(
        offsets, regions->mapping_block_bytes(), targets);
  }
  const auto& members = mapping_groups_.at(membership->second);
  size_t common_block_bytes = 0;
  for (const std::string& member_id : members) {
    common_block_bytes = std::gcd(
        common_block_bytes, find_regions(member_id)->mapping_block_bytes());
  }
  for (const std::string& member_id : members) {
    if (!find_regions(member_id)->collect_page_targets(
            offsets, common_block_bytes, targets)) {
      return false;
    }
  }
  return true;
}

bool VmmKVRegistry::can_prepare_mapping(
    const std::string& model_id,
    const std::vector<offset_t>& offsets,
    std::optional<VmmKVPartition> partition) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::unordered_set<offset_t> unique_offsets(offsets.begin(),
                                                    offsets.end());
  if (unique_offsets.size() != offsets.size()) {
    return false;
  }
  std::vector<std::pair<MappedVirtualMemoryRegion*, offset_t>> targets;
  if (!collect_page_targets(model_id, partition, offsets, targets)) {
    return false;
  }
  return std::all_of(targets.begin(), targets.end(), [](const auto& target) {
    return target.first->get_phy_page_id(target.second) < 0;
  });
}

bool VmmKVRegistry::map(const std::string& model_id,
                        const std::vector<offset_t>& offsets,
                        std::optional<VmmKVPartition> partition) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::pair<MappedVirtualMemoryRegion*, offset_t>> targets;
  if (!collect_page_targets(model_id, partition, offsets, targets) ||
      !MappedVirtualMemoryRegion::map_pages(targets)) {
    return false;
  }
  if (!offsets.empty()) {
    const auto membership = member_groups_.find(model_id);
    if (membership == member_groups_.end()) {
      find_regions(model_id, partition)->mapping_unit_ =
          VmmKVRegions::MappingUnit::PAGE;
    } else {
      for (const auto& member : mapping_groups_.at(membership->second)) {
        find_regions(member)->mapping_unit_ = VmmKVRegions::MappingUnit::PAGE;
      }
    }
  }
  return true;
}

bool VmmKVRegistry::unmap(const std::string& model_id,
                          const std::vector<offset_t>& offsets,
                          std::optional<VmmKVPartition> partition) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::pair<MappedVirtualMemoryRegion*, offset_t>> targets;
  if (!collect_page_targets(model_id, partition, offsets, targets)) {
    return false;
  }
  for (const auto& [region, offset] : targets) {
    CHECK(region->unmap(offset));
  }
  return true;
}

bool VmmKVRegistry::map_blocks(const std::string& model_id,
                               VmmKVPartition partition,
                               std::vector<int32_t> block_ids) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* regions = find_regions(model_id, partition);
  // Mapping groups use the existing atomic, common-page protocol.
  return regions && !member_groups_.contains(model_id) &&
         regions->update_blocks(std::move(block_ids),
                                VmmKVRegions::Operation::MAP);
}

bool VmmKVRegistry::unmap_blocks(const std::string& model_id,
                                 VmmKVPartition partition,
                                 std::vector<int32_t> block_ids) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* regions = find_regions(model_id, partition);
  return regions && !member_groups_.contains(model_id) &&
         regions->update_blocks(std::move(block_ids),
                                VmmKVRegions::Operation::UNMAP);
}

std::optional<int64_t> VmmKVRegistry::num_layers(
    const std::string& model_id,
    std::optional<VmmKVPartition> partition) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto* regions = find_regions(model_id, partition);
  if (!regions) {
    return std::nullopt;
  }
  return regions->num_layers();
}

std::optional<VmmKVBlockGlobalOffsets>
VmmKVRegistry::get_global_offsets_for_block(
    const std::string& model_id,
    int64_t layer_id,
    int64_t block_id,
    std::optional<VmmKVPartition> partition) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto* regions = find_regions(model_id, partition);
  if (!regions) {
    LOG(ERROR) << "Model " << model_id << " has no KV cache regions";
    return std::nullopt;
  }
  return regions->get_global_offsets_for_block(layer_id, block_id);
}

std::pair<uint64_t, uint64_t> VmmKVRegistry::get_global_offsets_for_block(
    const std::string& model_id,
    int64_t layer_id,
    int64_t block_id,
    size_t block_size) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto* regions = find_regions(model_id);
  if (!regions) {
    LOG(ERROR) << "Model " << model_id << " has no KV cache regions";
    return {UINT64_MAX, UINT64_MAX};
  }
  return regions->get_global_offsets_for_block(layer_id, block_id, block_size);
}

void VmmKVRegistry::erase(const std::string& model_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto membership = member_groups_.find(model_id);
  if (membership == member_groups_.end()) {
    regions_.erase(model_id);
    return;
  }
  const auto group = mapping_groups_.find(membership->second);
  for (const std::string& member_id : group->second) {
    member_groups_.erase(member_id);
    regions_.erase(member_id);
  }
  mapping_groups_.erase(group);
}

void VmmKVRegistry::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  mapping_groups_.clear();
  member_groups_.clear();
  regions_.clear();
  initialized_ = false;
  page_size_ = 0;
}

}  // namespace xllm

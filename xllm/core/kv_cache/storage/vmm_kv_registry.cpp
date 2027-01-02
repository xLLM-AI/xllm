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

#include "core/common/types.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/platform/device.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

VmmKVBlocks partition_blocks(VmmKVPartition partition,
                             std::vector<int32_t> block_ids) {
  VmmKVBlocks blocks;
  blocks.reserve(1);
  blocks.emplace_back(partition, std::move(block_ids));
  return blocks;
}

}  // namespace

std::unique_lock<std::mutex> VmmKVRegistry::lock_model(
    const std::string& model_id) const {
  std::unique_lock<std::mutex> lock(mutex_);
  initialization_done_.wait(lock, [&] {
    if (initializing_.empty()) {
      return true;
    }
    const auto member = member_groups_.find(model_id);
    const auto& id = member == member_groups_.end() ? model_id : member->second;
    return !initializing_.contains(id);
  });
  return lock;
}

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
    const std::vector<bool>& layer_owned,
    CachePacking packing,
    BlockType pool) {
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
          ? partitions
                .emplace_back(partition, pool, std::make_unique<VmmKVRegions>())
                .regions
          : it->regions;
  if (role == KVCacheTensorRole::KEY) {
    regions->packed_mla_ = packing == CachePacking::MLA_C8;
  }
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
    return group->second.members == member_ids;
  }
  MappingGroup mapping;
  const auto target = regions_.find(group_id);
  const bool partitioned =
      target != regions_.end() &&
      std::ranges::any_of(target->second, [](const auto& entry) {
        return entry.regions->conv_.owners != 0 || entry.regions->packed_mla_;
      });
  std::unordered_map<CacheNamespace, std::string> owners;
  for (const std::string& member_id : member_ids) {
    const auto member = regions_.find(member_id);
    if (member == regions_.end() || member_groups_.contains(member_id) ||
        (!partitioned && member->second.size() != 1)) {
      LOG(ERROR) << "KV mapping group member is unavailable: " << member_id;
      return false;
    }
    for (const auto& [partition, pool, regions] : member->second) {
      if (regions->mapping_started()) {
        return false;
      }
      if (!partitioned) {
        if (regions->mapping_block_bytes() == 0) {
          return false;
        }
        continue;
      }
      const auto [it, inserted] =
          owners.try_emplace(partition.cache_namespace, member_id);
      if (!inserted && it->second != member_id) {
        return false;
      }
      // A history-only member has no recurrent storage to bind. Every
      // partition it does own must cover the group's logical ID space.
      const auto* logical =
          find_regions(group_id, VmmKVPartition{.ordinal = partition.ordinal});
      if (!logical || logical->num_blocks_ != regions->num_blocks_ ||
          (logical->conv_.owners != 0) != (regions->conv_.owners != 0)) {
        return false;
      }
      mapping.block_partitions[partition.ordinal].push_back(regions.get());
    }
  }
  for (const std::string& member_id : member_ids) {
    member_groups_.emplace(member_id, group_id);
  }
  mapping.members = std::move(member_ids);
  mapping_groups_.emplace(group_id, std::move(mapping));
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
  const auto& group = mapping_groups_.at(membership->second);
  if (!group.block_partitions.empty()) {
    return false;
  }
  const auto& members = group.members;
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
      for (const auto& member :
           mapping_groups_.at(membership->second).members) {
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
  return update_blocks(model_id,
                       partition_blocks(partition, std::move(block_ids)),
                       Operation::MAP,
                       /*require_change=*/false)
      .has_value();
}

bool VmmKVRegistry::unmap_blocks(const std::string& model_id,
                                 VmmKVPartition partition,
                                 std::vector<int32_t> block_ids) {
  return update_blocks(model_id,
                       partition_blocks(partition, std::move(block_ids)),
                       Operation::UNMAP,
                       /*require_change=*/false)
      .has_value();
}

std::optional<size_t> VmmKVRegistry::count_missing_pages(
    const std::string& model_id,
    VmmKVBlocks blocks) const {
  auto lock = lock_model(model_id);
  const auto batch = prepare_block_batch(
      model_id, std::move(blocks), Operation::MAP, /*require_change=*/true);
  if (!batch) {
    return std::nullopt;
  }
  return batch->physical_pages;
}

bool VmmKVRegistry::map_block_batch(const std::string& model_id,
                                    VmmKVBlocks blocks,
                                    size_t expected_pages) {
  return update_blocks(model_id,
                       std::move(blocks),
                       Operation::MAP,
                       /*require_change=*/true,
                       expected_pages)
      .has_value();
}

std::optional<size_t> VmmKVRegistry::unmap_block_batch(
    const std::string& model_id,
    VmmKVBlocks blocks) {
  return update_blocks(
      model_id, std::move(blocks), Operation::UNMAP, /*require_change=*/true);
}

std::optional<VmmKVRegistry::BlockBatch> VmmKVRegistry::prepare_block_batch(
    const std::string& model_id,
    VmmKVBlocks blocks,
    Operation operation,
    bool require_change) const {
  if (blocks.empty()) {
    return std::nullopt;
  }
  const auto group = mapping_groups_.find(model_id);
  if (member_groups_.contains(model_id) &&
      (!require_change || group == mapping_groups_.end() ||
       group->second.block_partitions.empty())) {
    return std::nullopt;
  }
  BlockBatch batch;
  const bool grouped = group != mapping_groups_.end();
  batch.partitions.reserve(blocks.size() *
                           (grouped ? group->second.members.size() : 1));
  const auto append = [&](VmmKVRegions* regions, std::vector<int32_t> ids) {
    // Repeated entries can touch the same physical page. Plan each owner once.
    const auto it =
        std::ranges::find(batch.partitions, regions, &PartitionUpdate::regions);
    if (it == batch.partitions.end()) {
      auto& update = batch.partitions.emplace_back();
      update.regions = regions;
      update.changes.block_ids = std::move(ids);
    } else {
      auto& merged = it->changes.block_ids;
      merged.insert(merged.end(), ids.begin(), ids.end());
    }
  };
  for (auto& [partition, ids] : blocks) {
    if (!grouped) {
      auto* regions = find_regions(model_id, partition);
      if (!regions) {
        return std::nullopt;
      }
      append(regions, std::move(ids));
      continue;
    }
    const auto& bindings = group->second.block_partitions;
    const auto it = bindings.find(partition.ordinal);
    if (partition.cache_namespace != CacheNamespace::MAIN ||
        it == bindings.end()) {
      return std::nullopt;
    }
    const auto& owners = it->second;
    for (size_t i = 1; i < owners.size(); ++i) {
      append(owners[i], ids);
    }
    append(owners.front(), std::move(ids));
  }
  for (auto& [regions, changes] : batch.partitions) {
    if (!regions->prepare_blocks(changes, operation, require_change)) {
      return std::nullopt;
    }
    for (const auto& [storage, begin, end] : changes.ranges) {
      batch.physical_pages += (end - begin) * storage->owners;
    }
  }
  return batch;
}

std::optional<size_t> VmmKVRegistry::update_blocks(
    const std::string& model_id,
    VmmKVBlocks blocks,
    Operation operation,
    bool require_change,
    std::optional<size_t> expected_pages) {
  // Only the group ID can change a bound group's block mappings. Requests
  // using a different member ID are rejected by prepare_block_batch.
  std::unique_lock<std::mutex> lock(mutex_);
  initialization_done_.wait(lock,
                            [&] { return !initializing_.contains(model_id); });
  const auto batch = prepare_block_batch(
      model_id, std::move(blocks), operation, require_change);
  if (!batch || (expected_pages && *expected_pages != batch->physical_pages)) {
    return std::nullopt;
  }
  std::vector<VmmKVRegions::PageTarget> targets;
  targets.reserve(batch->physical_pages);
  for (const auto& [regions, changes] : batch->partitions) {
    for (const auto& [storage, begin, end] : changes.ranges) {
      regions->append_pages(*storage, begin, end, targets);
    }
  }
  if (operation == Operation::MAP) {
    if (!targets.empty() && !MappedVirtualMemoryRegion::map_pages(targets)) {
      return std::nullopt;
    }
  } else {
    for (auto it = targets.rbegin(); it != targets.rend(); ++it) {
      CHECK(it->first->unmap(it->second));
    }
  }
  bool enqueued = false;
  for (const auto& [regions, changes] : batch->partitions) {
    // Padding can share an existing page and still need initialization.
    if (operation == Operation::MAP) {
      enqueued |= regions->enqueue_initialization(changes);
    }
    regions->commit_blocks(changes, operation);
  }
  if (enqueued) {
    // All partitions enqueue on the calling thread's stream on this device.
    // Keep the mappings alive and private until that stream has finished.
    initializing_.insert(model_id);
    lock.unlock();
    ScopeGuard finish([&] {
      {
        std::lock_guard<std::mutex> guard(mutex_);
        initializing_.erase(model_id);
      }
      initialization_done_.notify_all();
    });
    CHECK_EQ(Device(device_).current_stream()->synchronize(), 0);
  }
  return targets.size();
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
  auto lock = lock_model(model_id);
  const auto* regions = find_regions(model_id, partition);
  if (!regions) {
    LOG(ERROR) << "Model " << model_id << " has no KV cache regions";
    return std::nullopt;
  }
  return regions->get_global_offsets_for_block(layer_id, block_id);
}

std::optional<PinnedKVBlocks> VmmKVRegistry::pin_blocks(
    const std::string& model_id,
    const std::vector<uint64_t>& block_ids) const {
  auto lock = lock_model(model_id);
  const auto it = regions_.find(model_id);
  if (it == regions_.end() || it->second.size() != 1 ||
      it->second.front().partition.cache_namespace != CacheNamespace::MAIN) {
    return std::nullopt;
  }
  return it->second.front().regions->pin_blocks(block_ids);
}

std::optional<PinnedKVPartitions> VmmKVRegistry::pin_partitions(
    const std::string& model_id,
    const std::vector<KVTransferMapping>& mappings) const {
  auto lock = lock_model(model_id);
  const auto it = regions_.find(model_id);
  if (it == regions_.end()) {
    return std::nullopt;
  }
  PinnedKVPartitions result;
  std::vector<page_id_t> pages;
  for (const auto& mapping : mappings) {
    if (mapping.local_ids.empty()) {
      continue;
    }
    const VmmKVRegions* regions = nullptr;
    for (const auto& entry : it->second) {
      if (entry.partition.cache_namespace != CacheNamespace::MAIN ||
          cache_group_id(entry.pool) != mapping.group_id) {
        continue;
      }
      // Two independent window tables cannot share a single list of IDs.
      if (regions) {
        return std::nullopt;
      }
      regions = entry.regions.get();
    }
    if (!regions ||
        !regions->append_partition_ranges(
            mapping.group_id, mapping.local_ids, result.tensors, pages)) {
      return std::nullopt;
    }
  }
  result.lifetime =
      PhysicalPagePool::get_instance().pin_shared_pages(std::move(pages));
  if (!result.lifetime) {
    return std::nullopt;
  }
  return result;
}

std::pair<uint64_t, uint64_t> VmmKVRegistry::get_global_offsets_for_block(
    const std::string& model_id,
    int64_t layer_id,
    int64_t block_id,
    size_t block_size) const {
  auto lock = lock_model(model_id);
  const auto* regions = find_regions(model_id);
  if (!regions) {
    LOG(ERROR) << "Model " << model_id << " has no KV cache regions";
    return {UINT64_MAX, UINT64_MAX};
  }
  return regions->get_global_offsets_for_block(layer_id, block_id, block_size);
}

void VmmKVRegistry::erase(const std::string& model_id) {
  auto lock = lock_model(model_id);
  const auto membership = member_groups_.find(model_id);
  if (membership == member_groups_.end()) {
    regions_.erase(model_id);
    return;
  }
  const auto group = mapping_groups_.find(membership->second);
  for (const std::string& member_id : group->second.members) {
    member_groups_.erase(member_id);
    regions_.erase(member_id);
  }
  mapping_groups_.erase(group);
}

void VmmKVRegistry::clear() {
  std::unique_lock<std::mutex> lock(mutex_);
  initialization_done_.wait(lock, [this] { return initializing_.empty(); });
  mapping_groups_.clear();
  member_groups_.clear();
  regions_.clear();
  initialized_ = false;
  page_size_ = 0;
}

}  // namespace xllm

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

#include "core/kv_cache/storage/vmm_kv_regions.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>

#include "core/common/constants.h"
#include "core/framework/allocator/torch/mapped_virtual_memory_tensor_view.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/kv_cache/layout/vmm_kv_page_layout.h"

namespace xllm {
namespace {

bool append_block_ranges(const MappedVirtualMemoryRegion& region,
                         size_t block_id,
                         size_t block_bytes,
                         std::vector<VmmKVPageRange>& ranges,
                         std::vector<page_id_t>& pages) {
  // Tensor creation bounds the entire logical extent, including the last
  // partial page. No alignment padding belongs to a transferred block.
  const size_t page_size = region.page_size();
  size_t pos = block_id * block_bytes;
  const size_t end = pos + block_bytes;
  ranges.reserve((end - 1) / page_size - pos / page_size + 1);
  while (pos < end) {
    const size_t within = pos % page_size;
    const page_id_t page =
        region.get_phy_page_id(static_cast<offset_t>(pos - within));
    if (page < 0) {
      return false;
    }
    const size_t bytes = std::min(end - pos, page_size - within);
    ranges.emplace_back(static_cast<uint64_t>(page) * page_size + within,
                        bytes);
    pages.emplace_back(page);
    pos += bytes;
  }
  return true;
}

std::optional<uint64_t> get_role_block_global_offset(
    const MappedVirtualMemoryRegion& region,
    size_t block_id,
    size_t block_bytes) {
  const size_t page_size = region.page_size();
  if (block_bytes == 0 || block_bytes > page_size ||
      page_size % block_bytes != 0) {
    LOG(ERROR) << "Virtual memory transfer requires each block to divide one "
                  "physical page: block_bytes="
               << block_bytes << ", page_size=" << page_size;
    return std::nullopt;
  }
  if (block_id > std::numeric_limits<size_t>::max() / block_bytes) {
    LOG(ERROR) << "KV transfer block byte offset overflows";
    return std::nullopt;
  }
  const size_t block_offset = block_id * block_bytes;
  if (block_bytes > region.size() ||
      block_offset > region.size() - block_bytes) {
    LOG(ERROR) << "KV transfer block is outside its virtual region";
    return std::nullopt;
  }
  const size_t offset_within_page = block_offset % page_size;
  const size_t aligned_offset = block_offset - offset_within_page;
  if (aligned_offset >
      static_cast<size_t>(std::numeric_limits<offset_t>::max())) {
    LOG(ERROR) << "KV transfer mapping offset exceeds supported range";
    return std::nullopt;
  }
  const page_id_t page_id =
      region.get_phy_page_id(static_cast<offset_t>(aligned_offset));
  if (page_id < 0) {
    LOG(ERROR) << "KV transfer block is not mapped: block_id=" << block_id;
    return std::nullopt;
  }
  const uint64_t max_page_id =
      (UINT64_MAX - offset_within_page - block_bytes) / page_size;
  if (static_cast<uint64_t>(page_id) > max_page_id) {
    LOG(ERROR) << "KV transfer physical byte offset exceeds supported range";
    return std::nullopt;
  }
  return static_cast<uint64_t>(page_id) * page_size + offset_within_page;
}

}  // namespace

VmmKVRegions::TensorRegions& VmmKVRegions::tensor_regions(
    KVCacheTensorRole role) {
  switch (role) {
    case KVCacheTensorRole::KEY:
      return keys_;
    case KVCacheTensorRole::VALUE:
      return values_;
    case KVCacheTensorRole::INDEX:
      return indices_;
    case KVCacheTensorRole::INDEX_SCALE:
      return index_scales_;
    case KVCacheTensorRole::WINDOW:
      return window_;
    case KVCacheTensorRole::CONV:
      return conv_;
    case KVCacheTensorRole::SSM:
      return ssm_;
    case KVCacheTensorRole::KV_STATE:
    case KVCacheTensorRole::SCORE_STATE:
    case KVCacheTensorRole::INDEX_KV_STATE:
    case KVCacheTensorRole::INDEX_SCORE_STATE:
    case KVCacheTensorRole::COMPRESS_STATE:
    case KVCacheTensorRole::COMPRESS_INDEX_STATE:
      return compressor_states_.emplace_back();
    default:
      LOG(FATAL) << "Unsupported virtual cache storage: " << role.to_string();
      return keys_;
  }
}

std::vector<torch::Tensor> VmmKVRegions::create_tensors(
    KVCacheTensorRole role,
    const std::vector<int64_t>& dims,
    torch::ScalarType dtype,
    int64_t num_layers,
    const torch::Device& device,
    size_t page_size,
    const std::vector<bool>& layer_owned) {
  auto& storage = tensor_regions(role);
  auto& regions = storage.layers;
  const char* name = role.to_string();
  CHECK(num_layers_ == 0 || num_layers_ == num_layers)
      << "Number of KV cache layers mismatch";
  CHECK(regions.empty()) << name << " tensors already created";
  CHECK_GT(num_layers, 0);
  CHECK(layer_owned.empty() ||
        layer_owned.size() == static_cast<size_t>(num_layers))
      << name << " cache ownership mask must match num_layers";

  const size_t block_bytes =
      VmmKVPageLayout::tensor_block_bytes(dims, torch::elementSize(dtype));
  CHECK(num_blocks_ == 0 || num_blocks_ == static_cast<size_t>(dims.front()))
      << "Number of KV cache blocks mismatch";
  CHECK_LE(static_cast<size_t>(dims.front()),
           std::numeric_limits<offset_t>::max() / block_bytes);
  size_t size = static_cast<size_t>(dims.front()) * block_bytes;
  CHECK_GT(page_size, 0);
  CHECK_LE(size, std::numeric_limits<size_t>::max() - (page_size - 1));
  if (size % page_size != 0) {
    size_t aligned_size = ((size + page_size - 1) / page_size) * page_size;
    LOG(WARNING) << name << " tensor size " << size
                 << " is not aligned to page size " << page_size
                 << ", aligning to " << aligned_size;
    size = aligned_size;
  }

  page_size_ = page_size;
  num_layers_ = num_layers;
  num_blocks_ = static_cast<size_t>(dims.front());
  std::vector<torch::Tensor> tensors(num_layers);
  regions.resize(num_layers);
  for (int64_t i = 0; i < num_layers; ++i) {
    if (!layer_owned.empty() && !layer_owned[i]) {
      continue;
    }
    auto region =
        std::make_unique<MappedVirtualMemoryRegion>(size, device, page_size);
    tensors[i] = create_mapped_virtual_memory_tensor_view(
        *region, dtype, /*offset=*/0, dims);
    regions[i] = std::move(region);
    ++storage.owners;
  }
  if (storage.owners != 0) {
    storage.role = role;
    storage.block_bytes = block_bytes;
  }
  return tensors;
}

size_t VmmKVRegions::mapping_block_bytes() const {
  if (keys_.layers.empty() || values_.layers.empty() ||
      index_scales_.block_bytes != 0 || mapping_unit_ == MappingUnit::BLOCK) {
    return 0;
  }
  return std::gcd(std::gcd(keys_.block_bytes, values_.block_bytes),
                  indices_.block_bytes);
}

bool VmmKVRegions::collect_page_targets(
    const std::vector<offset_t>& offsets,
    size_t common_block_bytes,
    std::vector<PageTarget>& targets) const {
  const size_t model_block_bytes = mapping_block_bytes();
  if (model_block_bytes == 0 || common_block_bytes == 0 ||
      model_block_bytes % common_block_bytes != 0 ||
      page_size_ % common_block_bytes != 0) {
    LOG(ERROR) << "KV tensors have incompatible mapping geometry";
    return false;
  }

  const size_t blocks_per_page = page_size_ / common_block_bytes;
  const size_t complete_pages = num_blocks_ / blocks_per_page;
  for (offset_t offset : offsets) {
    if (offset < 0 || static_cast<size_t>(offset) % page_size_ != 0 ||
        static_cast<size_t>(offset) / page_size_ >= complete_pages) {
      LOG(ERROR) << "Invalid KV logical page offset " << offset;
      return false;
    }
  }

  // Complete logical pages have disjoint coverage. Keep the direct offset
  // calculation for the worker's existing page and mapping-group protocol.
  const size_t pages_per_offset =
      keys_.owners * (keys_.block_bytes / common_block_bytes) +
      values_.owners * (values_.block_bytes / common_block_bytes) +
      indices_.owners * (indices_.block_bytes / common_block_bytes);
  targets.reserve(targets.size() + offsets.size() * pages_per_offset);
  for (const auto* storage : {&keys_, &values_, &indices_}) {
    const size_t pages = storage->block_bytes / common_block_bytes;
    if (pages == 0) {
      continue;
    }
    for (offset_t offset : offsets) {
      const size_t begin = static_cast<size_t>(offset) / page_size_ * pages;
      append_pages(*storage, begin, begin + pages, targets);
    }
  }
  return true;
}

void VmmKVRegions::append_pages(const TensorRegions& storage,
                                size_t begin,
                                size_t end,
                                std::vector<PageTarget>& targets) const {
  for (const auto& layer : storage.layers) {
    if (!layer) {
      continue;
    }
    for (size_t page = begin; page < end; ++page) {
      targets.emplace_back(layer.get(),
                           static_cast<offset_t>(page * page_size_));
    }
  }
}

bool VmmKVRegions::prepare_blocks(BlockChanges& changes,
                                  Operation operation,
                                  bool require_change) {
  if (mapping_unit_ == MappingUnit::PAGE ||
      (keys_.owners == 0 && window_.owners == 0 &&
       (conv_.owners == 0 || ssm_.owners == 0))) {
    return false;
  }
  auto& block_ids = changes.block_ids;
  if (block_ids.empty()) {
    return true;
  }
  std::sort(block_ids.begin(), block_ids.end());
  if (block_ids.front() < 0 ||
      static_cast<size_t>(block_ids.back()) >= num_blocks_) {
    return false;
  }
  const bool mapping = operation == Operation::MAP;
  block_ids.erase(std::unique(block_ids.begin(), block_ids.end()),
                  block_ids.end());
  const size_t skipped = std::erase_if(block_ids, [&](int32_t block) {
    return mapped_blocks_.contains(block) == mapping;
  });
  if (require_change && skipped != 0) {
    return false;
  }
  if (block_ids.empty()) {
    return true;
  }

  const auto tensors = {
      &keys_, &values_, &indices_, &index_scales_, &window_, &conv_, &ssm_};
  changes.pages.reserve(block_ids.size());
  changes.ranges.reserve(tensors.size() + compressor_states_.size());
  for (auto* storage : tensors) {
    if (storage->owners != 0) {
      collect_block_pages(*storage, changes, operation);
    }
  }
  for (auto& storage : compressor_states_) {
    if (storage.owners != 0) {
      collect_block_pages(storage, changes, operation);
    }
  }
  return true;
}

void VmmKVRegions::commit_blocks(const BlockChanges& changes,
                                 Operation operation) {
  const auto& block_ids = changes.block_ids;
  if (block_ids.empty()) {
    return;
  }
  if (operation == Operation::MAP) {
    mapping_unit_ = MappingUnit::BLOCK;
    mapped_blocks_.insert(block_ids.begin(), block_ids.end());
  } else {
    for (int32_t block : block_ids) {
      mapped_blocks_.erase(block);
    }
  }
  for (const auto& [storage, page, references] : changes.pages) {
    if (references == 0) {
      storage->page_refs.erase(page);
    } else {
      storage->page_refs.insert_or_assign(page, references);
    }
  }
}

bool VmmKVRegions::enqueue_initialization(const BlockChanges& changes) const {
  if (changes.block_ids.empty()) {
    return false;
  }
  bool enqueued = false;
  const auto clear =
      [&](const TensorRegions& storage, size_t offset, size_t bytes) {
        for (const auto& layer : storage.layers) {
          if (layer) {
            create_mapped_virtual_memory_tensor_view(
                *layer, torch::kUInt8, offset, {static_cast<int64_t>(bytes)})
                .zero_();
            enqueued = true;
          }
        }
      };
  if (conv_.owners && changes.block_ids.front() == kPaddingLinearStateId) {
    // Graph padding may be read before the first write. Adjacent slots can
    // already be live on the same page, so clear only the padding slot.
    clear(conv_, 0, conv_.block_bytes);
    clear(ssm_, 0, ssm_.block_bytes);
  }
  if (packed_mla_ && index_scales_.owners) {
    // Match resident scale initialization without touching unmapped addresses
    // or erasing scales of live blocks sharing an existing page.
    for (const auto& [storage, begin, end] : changes.ranges) {
      if (storage == &index_scales_) {
        clear(*storage, begin * page_size_, (end - begin) * page_size_);
      }
    }
  }
  return enqueued;
}

void VmmKVRegions::collect_block_pages(TensorRegions& storage,
                                       BlockChanges& changes,
                                       Operation operation) const {
  // Sorted block IDs produce ordered byte intervals. Only the last page of
  // one interval can also be covered by a later block.
  auto& pages = changes.pages;
  const size_t first_change = pages.size();
  const size_t bytes = storage.block_bytes;
  for (size_t block : changes.block_ids) {
    const size_t begin = block * bytes / page_size_;
    const size_t end = ((block + 1) * bytes - 1) / page_size_ + 1;
    for (size_t page = begin; page < end; ++page) {
      if (pages.size() > first_change && pages.back().page == page) {
        ++pages.back().references;
      } else {
        pages.emplace_back(&storage, page, /*references=*/1);
      }
    }
  }

  // Only transitions to or from zero need device work.
  auto& ranges = changes.ranges;
  for (size_t i = first_change; i < pages.size(); ++i) {
    auto& change = pages[i];
    const auto it = storage.page_refs.find(change.page);
    const size_t current = it == storage.page_refs.end() ? 0 : it->second;
    change.references = operation == Operation::MAP
                            ? current + change.references
                            : current - change.references;
    if (current != 0 && change.references != 0) {
      continue;
    }
    if (!ranges.empty() && ranges.back().storage == &storage &&
        ranges.back().end == change.page) {
      ++ranges.back().end;
    } else {
      ranges.emplace_back(&storage, change.page, change.page + 1);
    }
  }
}

bool VmmKVRegions::append_partition_ranges(
    int32_t group_id,
    const std::vector<uint64_t>& block_ids,
    std::vector<PinnedKVTensor>& tensors,
    std::vector<page_id_t>& pages) const {
  // An unmapped block may still share its physical pages with a live neighbor.
  for (uint64_t id : block_ids) {
    if (id >= num_blocks_ ||
        !mapped_blocks_.contains(static_cast<int64_t>(id))) {
      return false;
    }
  }
  const auto append = [&](const TensorRegions& storage) {
    for (size_t layer = 0; layer < storage.layers.size(); ++layer) {
      const auto& region = storage.layers[layer];
      if (!region) {
        continue;
      }
      auto& tensor = tensors.emplace_back(
          PinnedKVTensor{group_id,
                         static_cast<int64_t>(layer),
                         static_cast<int32_t>(storage.role),
                         {}});
      tensor.blocks.reserve(block_ids.size());
      for (size_t block : block_ids) {
        if (!append_block_ranges(*region,
                                 block,
                                 storage.block_bytes,
                                 tensor.blocks.emplace_back(),
                                 pages)) {
          return false;
        }
      }
    }
    return true;
  };
  for (const auto* storage :
       {&keys_, &values_, &indices_, &index_scales_, &window_, &conv_, &ssm_}) {
    if (!append(*storage)) {
      return false;
    }
  }
  for (const auto& storage : compressor_states_) {
    if (!append(storage)) {
      return false;
    }
  }
  return true;
}

std::optional<PinnedKVBlocks> VmmKVRegions::pin_blocks(
    const std::vector<uint64_t>& block_ids) const {
  if (block_ids.empty() || keys_.owners != static_cast<size_t>(num_layers_) ||
      values_.owners != static_cast<size_t>(num_layers_) ||
      index_scales_.owners != 0 || packed_mla_) {
    return std::nullopt;
  }
  for (uint64_t id : block_ids) {
    if (id >= num_blocks_ ||
        (mapping_unit_ == MappingUnit::BLOCK &&
         !mapped_blocks_.contains(static_cast<int64_t>(id)))) {
      return std::nullopt;
    }
  }
  PinnedKVBlocks result;
  result.layers.resize(num_layers_);
  std::vector<page_id_t> pages;
  pages.reserve((keys_.owners + values_.owners + indices_.owners) *
                block_ids.size());
  for (size_t layer = 0; layer < result.layers.size(); ++layer) {
    auto& blocks = result.layers[layer];
    blocks.reserve(block_ids.size());
    const bool has_index = !indices_.layers.empty() && indices_.layers[layer];
    for (size_t block : block_ids) {
      auto& ranges = blocks.emplace_back();
      if (!append_block_ranges(*keys_.layers[layer],
                               block,
                               keys_.block_bytes,
                               ranges.key,
                               pages) ||
          !append_block_ranges(*values_.layers[layer],
                               block,
                               values_.block_bytes,
                               ranges.value,
                               pages) ||
          (has_index && !append_block_ranges(*indices_.layers[layer],
                                             block,
                                             indices_.block_bytes,
                                             ranges.index,
                                             pages))) {
        return std::nullopt;
      }
    }
  }
  result.lifetime =
      PhysicalPagePool::get_instance().pin_shared_pages(std::move(pages));
  if (!result.lifetime) {
    return std::nullopt;
  }
  return result;
}

std::optional<VmmKVBlockGlobalOffsets>
VmmKVRegions::get_global_offsets_for_block(int64_t layer_id,
                                           int64_t block_id) const {
  if (layer_id < 0 || layer_id >= num_layers_ || block_id < 0 ||
      static_cast<uint64_t>(block_id) >= num_blocks_) {
    LOG(ERROR) << "Invalid virtual KV transfer block: layer_id=" << layer_id
               << ", block_id=" << block_id;
    return std::nullopt;
  }
  if (index_scales_.block_bytes != 0 || (mapping_unit_ == MappingUnit::BLOCK &&
                                         !mapped_blocks_.contains(block_id))) {
    return std::nullopt;
  }
  if (keys_.layers.empty() || values_.layers.empty()) {
    LOG(ERROR) << "KV tensors not created";
    return std::nullopt;
  }
  if (keys_.layers[layer_id] == nullptr ||
      values_.layers[layer_id] == nullptr) {
    return std::nullopt;
  }
  const auto k_offset =
      get_role_block_global_offset(*keys_.layers[layer_id],
                                   static_cast<size_t>(block_id),
                                   keys_.block_bytes);
  const auto v_offset =
      get_role_block_global_offset(*values_.layers[layer_id],
                                   static_cast<size_t>(block_id),
                                   values_.block_bytes);
  if (!k_offset.has_value() || !v_offset.has_value()) {
    return std::nullopt;
  }
  VmmKVBlockGlobalOffsets offsets{
      k_offset.value(), v_offset.value(), std::nullopt};
  if (!indices_.layers.empty() && indices_.layers[layer_id] != nullptr) {
    offsets.index_offset =
        get_role_block_global_offset(*indices_.layers[layer_id],
                                     static_cast<size_t>(block_id),
                                     indices_.block_bytes);
    if (!offsets.index_offset.has_value()) {
      return std::nullopt;
    }
  }
  return offsets;
}

std::pair<uint64_t, uint64_t> VmmKVRegions::get_global_offsets_for_block(
    int64_t layer_id,
    int64_t block_id,
    size_t block_size) const {
  constexpr uint64_t kInvalidOffset = UINT64_MAX;
  if (layer_id < 0 || layer_id >= num_layers_) {
    LOG(ERROR) << "Invalid layer_id " << layer_id
               << " (num_layers=" << num_layers_ << ")";
    return {kInvalidOffset, kInvalidOffset};
  }
  if (index_scales_.block_bytes != 0 ||
      (mapping_unit_ == MappingUnit::BLOCK &&
       (block_size != keys_.block_bytes ||
        !mapped_blocks_.contains(block_id)))) {
    return {kInvalidOffset, kInvalidOffset};
  }
  if (keys_.layers.empty() || values_.layers.empty()) {
    LOG(ERROR) << "KV tensors not created";
    return {kInvalidOffset, kInvalidOffset};
  }
  if (keys_.block_bytes != values_.block_bytes || indices_.block_bytes != 0) {
    LOG(ERROR) << "Virtual memory KV transfer requires equal key and value "
                  "block sizes without INDEX cache";
    return {kInvalidOffset, kInvalidOffset};
  }

  if (block_id < 0 || block_size == 0 ||
      static_cast<uint64_t>(block_id) >
          std::numeric_limits<size_t>::max() / block_size) {
    LOG(ERROR) << "Invalid KV block geometry: block_id=" << block_id
               << ", block_size=" << block_size;
    return {kInvalidOffset, kInvalidOffset};
  }

  const auto& k_region = keys_.layers[layer_id];
  const auto& v_region = values_.layers[layer_id];
  if (k_region == nullptr || v_region == nullptr) {
    return {kInvalidOffset, kInvalidOffset};
  }
  const size_t block_offset = static_cast<size_t>(block_id) * block_size;
  if (block_size > k_region->size() || block_size > v_region->size() ||
      block_offset > k_region->size() - block_size ||
      block_offset > v_region->size() - block_size) {
    LOG(ERROR) << "KV block " << block_id << " is outside layer " << layer_id
               << " regions";
    return {kInvalidOffset, kInvalidOffset};
  }

  const size_t page_size = k_region->page_size();
  if (page_size == 0 || v_region->page_size() != page_size) {
    LOG(ERROR) << "KV regions have incompatible page sizes";
    return {kInvalidOffset, kInvalidOffset};
  }
  const size_t offset_within_page = block_offset % page_size;
  if (block_size > page_size - offset_within_page) {
    LOG(ERROR) << "KV block " << block_id << " spans multiple physical pages";
    return {kInvalidOffset, kInvalidOffset};
  }

  const size_t aligned_offset = block_offset - offset_within_page;
  if (aligned_offset >
      static_cast<size_t>(std::numeric_limits<offset_t>::max())) {
    LOG(ERROR) << "KV mapping offset exceeds supported range";
    return {kInvalidOffset, kInvalidOffset};
  }
  const offset_t local_offset = static_cast<offset_t>(aligned_offset);
  const page_id_t k_page_id = k_region->get_phy_page_id(local_offset);
  if (k_page_id < 0) {
    LOG(ERROR) << "K cache block " << block_id << " at layer " << layer_id
               << " is not mapped (local_offset=" << local_offset << ")";
    return {kInvalidOffset, kInvalidOffset};
  }

  const page_id_t v_page_id = v_region->get_phy_page_id(local_offset);
  if (v_page_id < 0) {
    LOG(ERROR) << "V cache block " << block_id << " at layer " << layer_id
               << " is not mapped (local_offset=" << local_offset << ")";
    return {kInvalidOffset, kInvalidOffset};
  }

  const uint64_t max_page_id =
      (kInvalidOffset - 1 - offset_within_page) / page_size;
  if (static_cast<uint64_t>(k_page_id) > max_page_id ||
      static_cast<uint64_t>(v_page_id) > max_page_id) {
    LOG(ERROR) << "KV physical page offset exceeds supported range";
    return {kInvalidOffset, kInvalidOffset};
  }
  return {static_cast<uint64_t>(k_page_id) * page_size + offset_within_page,
          static_cast<uint64_t>(v_page_id) * page_size + offset_within_page};
}

}  // namespace xllm

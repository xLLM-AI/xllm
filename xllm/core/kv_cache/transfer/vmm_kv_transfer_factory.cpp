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

#include "core/kv_cache/transfer/vmm_kv_transfer_factory.h"

#include <glog/logging.h>

#include <limits>
#include <utility>

#include "core/framework/allocator/global_virtual_memory_region.h"
#include "core/framework/allocator/virtual_memory/physical_page_pool.h"
#include "core/kv_cache/storage/vmm_kv_registry.h"

namespace xllm {
namespace {

class RegistryKVTransferProvider final : public VmmKVTransferProvider {
 public:
  RegistryKVTransferProvider(VmmKVRegistry& registry,
                             GlobalVirtualMemoryRegion& region)
      : registry_(registry), region_(region) {}

  VmmKVTransferRegion memory_region() const override {
    auto lifetime = region_.try_acquire_contiguous_mapping_lease();
    const bool fully_resident = lifetime != nullptr;
    return {region_.base_vaddr(),
            region_.total_size(),
            std::move(lifetime),
            region_.page_size(),
            fully_resident,
            PhysicalPagePool::get_instance().is_elastic()};
  }

  std::optional<PinnedKVBlocks> pin_blocks(
      const std::string& model_id,
      const std::vector<uint64_t>& block_ids) const override {
    return registry_.pin_blocks(model_id, block_ids);
  }

  std::optional<PinnedKVPartitions> pin_partitions(
      const std::string& model_id,
      const std::vector<KVTransferMapping>& mappings) const override {
    return registry_.pin_partitions(model_id, mappings);
  }

  std::optional<VmmKVBlockGlobalOffsets> get_global_offsets_for_block(
      const std::string& model_id,
      int64_t layer_id,
      uint64_t block_id) const override {
    if (block_id > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      LOG(ERROR) << "KV cache transfer block id exceeds int64_t range: "
                 << block_id;
      return std::nullopt;
    }
    if (!region_.is_initialized()) {
      LOG(ERROR) << "Global memory region is not initialized";
      return std::nullopt;
    }
    return registry_.get_global_offsets_for_block(
        model_id, layer_id, static_cast<int64_t>(block_id));
  }

  std::pair<uint64_t, uint64_t> get_global_offsets_for_block(
      const std::string& model_id,
      int64_t layer_id,
      uint64_t block_id,
      size_t block_size) const override {
    if (block_id > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      LOG(ERROR) << "KV cache transfer block id exceeds int64_t range: "
                 << block_id;
      return {UINT64_MAX, UINT64_MAX};
    }
    if (!region_.is_initialized()) {
      LOG(ERROR) << "Global memory region is not initialized";
      return {UINT64_MAX, UINT64_MAX};
    }
    return registry_.get_global_offsets_for_block(
        model_id, layer_id, static_cast<int64_t>(block_id), block_size);
  }

 private:
  VmmKVRegistry& registry_;
  GlobalVirtualMemoryRegion& region_;
};

}  // namespace

std::unique_ptr<VmmKVTransferProvider> create_vmm_kv_transfer_provider(
    VmmKVRegistry& registry,
    GlobalVirtualMemoryRegion& region) {
  return std::make_unique<RegistryKVTransferProvider>(registry, region);
}

}  // namespace xllm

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

#include "core/kv_cache/storage/vmm_kv_tensor_allocator.h"

#include <glog/logging.h>

#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/storage/vmm_kv_registry.h"

namespace xllm {
namespace {

class VmmKVTensorAllocator final : public KVTensorAllocator {
 public:
  explicit VmmKVTensorAllocator(int64_t num_layers) : num_layers_(num_layers) {}

  void bind_row(VmmKVRegistry& registry,
                const std::string& model_id,
                VmmKVPartition partition,
                const CacheAllocationRow& row,
                std::span<const int32_t> layers,
                int64_t num_blocks) {
    if (layers.empty()) {
      return;
    }
    std::vector<bool> owned(num_layers_, false);
    for (int32_t layer : layers) {
      owned.at(layer) = true;
    }
    // One slot owns every SSM checkpoint row. Keep the slot as the leading
    // mapping dimension, then expose the flat row indices used by kernels.
    auto dims = row.bind(num_blocks);
    if (row.rows_per_unit() > 1) {
      dims.front() = num_blocks;
      dims.insert(dims.begin() + 1, row.rows_per_unit());
    }
    auto tensors = registry.create_tensors(model_id,
                                           partition,
                                           row.role(),
                                           dims,
                                           row.dtype(),
                                           num_layers_,
                                           owned,
                                           row.packing(),
                                           row.pool());
    if (row.rows_per_unit() > 1) {
      for (int32_t layer : layers) {
        tensors[layer] = tensors[layer].flatten(0, 1);
      }
    }
    // Views share their physical row and never reserve a second region.
    for (const auto& view : row.views()) {
      std::vector<torch::Tensor> aliases(num_layers_);
      for (int32_t layer : layers) {
        aliases[layer] = tensors[layer].narrow(-1, view.offset, view.width);
      }
      bind(view.role, layers, std::move(aliases));
    }
    bind(row.role(), layers, std::move(tensors));
  }

  void begin_layer(int64_t layer_id) override {
    CHECK_GE(layer_id, 0);
    CHECK_LT(layer_id, num_layers_);
    layer_id_ = layer_id;
  }

  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    CHECK_GE(layer_id_, 0)
        << "Call begin_layer before allocating virtual cache tensors";
    const auto it = tensors_.find(role);
    CHECK(it != tensors_.end() && it->second[layer_id_].defined())
        << "Layer " << layer_id_ << " does not own virtual cache tensor "
        << role.to_string();
    const auto& tensor = it->second[layer_id_];
    CHECK_EQ(tensor.device(), device);
    CHECK_EQ(tensor.scalar_type(), dtype);
    CHECK(tensor.sizes().equals(shape));
    return tensor;
  }

 private:
  void bind(KVCacheTensorRole role,
            std::span<const int32_t> layers,
            std::vector<torch::Tensor> tensors) {
    // Multiple rows and table slots can own the same role on disjoint layers.
    const auto [it, inserted] = tensors_.try_emplace(role, std::move(tensors));
    if (inserted) {
      return;
    }
    for (int32_t layer : layers) {
      CHECK(!it->second[layer].defined())
          << "Duplicate virtual cache tensor " << role.to_string()
          << " for layer " << layer;
      it->second[layer] = std::move(tensors[layer]);
    }
  }

  int64_t num_layers_;
  int64_t layer_id_ = -1;
  std::unordered_map<KVCacheTensorRole::Value, std::vector<torch::Tensor>>
      tensors_;
};

}  // namespace

std::shared_ptr<KVTensorAllocator> create_vmm_kv_tensor_allocator(
    VmmKVRegistry& registry,
    const std::string& model_id,
    CacheNamespace cache_namespace,
    const KVCacheAllocation& allocation) {
  const auto& layout = *allocation.layout;
  const auto& counts = allocation.shape.key_cache_shape();
  auto allocator = std::make_shared<VmmKVTensorAllocator>(layout.num_layers());
  if (!layout.is_grouped()) {
    const auto& history = layout.paged_partition();
    const uint32_t history_ordinal = history ? history->id().ordinal : 0;
    for (const auto& row : layout.allocation_rows()) {
      VmmKVPartition partition{cache_namespace, history_ordinal};
      int64_t blocks = counts.front();
      if (row.pool() == BlockType::LINEAR && !row.layers().empty()) {
        partition.ordinal = layout.recurrent_partition()->id().ordinal;
        blocks = allocation.shape.conv_cache_shape().front();
      }
      allocator->bind_row(
          registry, model_id, partition, row, row.layers(), blocks);
    }
    return allocator;
  }
  for (const auto& slot : layout.cache_tables().slots()) {
    // The wire shape keeps both counts even if the first history is absent.
    const bool first_pool =
        slot.pool == BlockType::C1 || slot.pool == BlockType::C4;
    const int64_t blocks = slot.pool == BlockType::SWA
                               ? counts.at(0)
                               : counts.at(first_pool ? 1 : 2);
    const VmmKVPartition partition{cache_namespace, slot.partition_id.ordinal};
    for (const auto& row : layout.allocation_rows()) {
      allocator->bind_row(registry,
                          model_id,
                          partition,
                          row,
                          layout.layers_for_slot(slot, row),
                          blocks);
    }
  }
  return allocator;
}

std::shared_ptr<KVTensorAllocator> create_vmm_kv_tensor_allocator(
    VmmKVRegistry& registry,
    const std::string& model_id,
    CacheNamespace cache_namespace,
    const ModelCacheLayout& layout,
    int64_t num_blocks) {
  const auto& partition = layout.paged_partition();
  return create_vmm_kv_tensor_allocator(
      registry,
      model_id,
      {cache_namespace, partition ? partition->id().ordinal : 0},
      layout.num_layers(),
      layout.allocation_rows(),
      num_blocks);
}

std::shared_ptr<KVTensorAllocator> create_vmm_kv_tensor_allocator(
    VmmKVRegistry& registry,
    const std::string& model_id,
    VmmKVPartition partition,
    int64_t num_layers,
    const std::vector<CacheAllocationRow>& rows,
    int64_t num_blocks) {
  auto allocator = std::make_shared<VmmKVTensorAllocator>(num_layers);
  for (const auto& row : rows) {
    allocator->bind_row(
        registry, model_id, partition, row, row.layers(), num_blocks);
  }
  return allocator;
}

}  // namespace xllm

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

#include <unordered_map>
#include <utility>
#include <vector>

#include "core/kv_cache/layout/kv_cache_allocation.h"
#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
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
                int64_t num_blocks) {
    if (row.layers().empty() ||
        VmmKVLayout::placement(row.role()) == CachePlacement::RESIDENT) {
      return;
    }
    std::vector<bool> owned(num_layers_, false);
    for (int32_t layer : row.layers()) {
      owned.at(layer) = true;
    }
    auto tensors = registry.create_tensors(model_id,
                                           partition,
                                           row.role(),
                                           row.bind(num_blocks),
                                           row.dtype(),
                                           num_layers_,
                                           owned);
    // Views share their physical row and never reserve a second region.
    for (const auto& view : row.views()) {
      std::vector<torch::Tensor> aliases(num_layers_);
      for (int32_t layer : row.layers()) {
        aliases[layer] = tensors[layer].narrow(-1, view.offset, view.width);
      }
      bind(view.role, row.layers(), std::move(aliases));
    }
    bind(row.role(), row.layers(), std::move(tensors));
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
            const std::vector<int32_t>& layers,
            std::vector<torch::Tensor> tensors) {
    // C4 and C128 both own KEY tensors, on disjoint sets of layers.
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
  if (!layout.is_grouped()) {
    return create_vmm_kv_tensor_allocator(
        registry, model_id, cache_namespace, layout, counts.at(0));
  }

  CHECK(!layout.grouped_kv_reuse())
      << "Virtual memory does not support DeepSeek V4.1 history";
  auto allocator = std::make_shared<VmmKVTensorAllocator>(layout.num_layers());
  for (const auto& slot : layout.cache_tables().history()) {
    // The wire shape always includes both pools, even if only C128 is active.
    const int64_t blocks = counts.at(slot.pool == BlockType::C4 ? 1 : 2);
    const VmmKVPartition partition{cache_namespace, slot.partition_id.ordinal};
    for (const auto& row : layout.allocation_rows()) {
      if (row.pool() == slot.pool) {
        allocator->bind_row(registry, model_id, partition, row, blocks);
      }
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
    allocator->bind_row(registry, model_id, partition, row, num_blocks);
  }
  return allocator;
}

}  // namespace xllm

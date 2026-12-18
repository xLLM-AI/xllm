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

#include "core/kv_cache/layout/vmm_kv_layout.h"

#include <glog/logging.h>

#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/layout/model_cache_layout.h"

namespace xllm {

VmmKVLayout::VmmKVLayout(const KVCacheCapacity& capacity) {
  const ModelCacheLayout& model_layout = *capacity.model_layout();
  const torch::ScalarType dtype = model_layout.dtype();
  CHECK(!model_layout.is_grouped())
      << "Virtual memory does not support grouped KV cache";
  CHECK(!model_layout.enable_kpool_cache())
      << "Virtual memory does not support KPool cache";
  CHECK(!model_layout.use_npu_nz_layout())
      << "Virtual memory does not support the NPU NZ KV cache layout.";
  CHECK_EQ(capacity.shared_slot_bytes(), 0)
      << "Virtual memory cannot use static shared KV cache slabs";
  CHECK(model_layout.full_kv_dtype() != CacheScalarType::FLOAT8_E4M3FN)
      << "Virtual memory does not support FP8 KV cache";
  CHECK(capacity.scale_slot_size() == 0 &&
        !capacity.enable_mla_kv_cache_quant())
      << "Virtual memory does not support quantized KV cache";
  const KVCacheShape shape(capacity, model_layout);
  CHECK(shape.has_value_cache_shape())
      << "Virtual memory requires separate key and value tensors";
  CHECK(!capacity.enable_indexer_cache_quant() &&
        !shape.has_index_cache_scale_shape())
      << "Virtual memory does not support quantized indexer cache";
  const size_t full_attention_layers = model_layout.full_layers().size();
  const size_t indexer_count = model_layout.indexer_layers().size();
  CHECK_GT(full_attention_layers, 0)
      << "Virtual memory requires at least one full-attention layer";
  const size_t element_size = torch::elementSize(dtype);
  tensor_block_bytes_.reserve(3);
  tensor_counts_.reserve(3);
  tensor_block_bytes_.emplace_back(VmmKVPageLayout::tensor_block_bytes(
      shape.key_cache_shape(), element_size));
  tensor_block_bytes_.emplace_back(VmmKVPageLayout::tensor_block_bytes(
      shape.value_cache_shape(), element_size));
  tensor_counts_.assign(2, full_attention_layers);
  if (shape.has_index_cache_shape()) {
    CHECK_EQ(dtype, torch::kBFloat16)
        << "Virtual memory indexer cache requires BF16";
    CHECK_EQ(shape.index_cache_shape().front(),
             shape.key_cache_shape().front());
    if (indexer_count > 0) {
      tensor_block_bytes_.emplace_back(VmmKVPageLayout::tensor_block_bytes(
          shape.index_cache_shape(), element_size));
      tensor_counts_.emplace_back(indexer_count);
    }
  }
}

void VmmKVLayout::append(VmmKVLayout layout) {
  tensor_block_bytes_.reserve(tensor_block_bytes_.size() +
                              layout.tensor_block_bytes_.size());
  tensor_counts_.reserve(tensor_counts_.size() + layout.tensor_counts_.size());
  tensor_block_bytes_.insert(tensor_block_bytes_.end(),
                             layout.tensor_block_bytes_.begin(),
                             layout.tensor_block_bytes_.end());
  tensor_counts_.insert(tensor_counts_.end(),
                        layout.tensor_counts_.begin(),
                        layout.tensor_counts_.end());
}

VmmKVPageLayout VmmKVLayout::page_layout(size_t page_size) const {
  return VmmKVPageLayout(tensor_block_bytes_, page_size);
}

size_t VmmKVLayout::physical_pages(size_t page_size) const {
  return page_layout(page_size).physical_pages(tensor_counts_);
}

size_t VmmKVLayout::block_capacity(size_t physical_page_budget,
                                   size_t page_size) const {
  return page_layout(page_size).block_capacity(physical_page_budget,
                                               tensor_counts_);
}

void VmmKVLayout::validate_pd_page_size(size_t page_size) const {
  for (size_t bytes : tensor_block_bytes_) {
    CHECK_LE(bytes, page_size)
        << "Virtual memory PD requires each tensor block to fit one page";
    CHECK_EQ(page_size % bytes, 0)
        << "Virtual memory PD tensor blocks must divide the page size";
  }
}

}  // namespace xllm

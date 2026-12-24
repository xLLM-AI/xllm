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
#include "core/kv_cache/layout/model_cache_layout.h"

namespace xllm {

CachePlacement VmmKVLayout::placement(KVCacheTensorRole role) {
  switch (role) {
    case KVCacheTensorRole::KEY:
    case KVCacheTensorRole::VALUE:
    case KVCacheTensorRole::INDEX:
    case KVCacheTensorRole::INDEX_SCALE:
      return CachePlacement::VMM;
    case KVCacheTensorRole::CONV:
    case KVCacheTensorRole::SSM:
      return CachePlacement::RESIDENT;
    default:
      LOG(FATAL) << "Unsupported virtual cache tensor: " << role.to_string();
      return CachePlacement::RESIDENT;
  }
}

VmmKVLayout::VmmKVLayout(const KVCacheCapacity& capacity) {
  const ModelCacheLayout& model_layout = *capacity.model_layout();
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
  CHECK(!model_layout.enable_kv_cache_quant() &&
        !model_layout.enable_mla_kv_cache_quant())
      << "Virtual memory does not support quantized KV cache";
  CHECK(model_layout.find_standard_row(KVCacheTensorRole::VALUE))
      << "Virtual memory requires separate key and value tensors";
  CHECK(!model_layout.enable_indexer_cache_quant())
      << "Virtual memory does not support quantized indexer cache";
  CHECK(!model_layout.full_layers().empty())
      << "Virtual memory requires at least one full-attention layer";
  CHECK_GT(capacity.n_blocks(), 0);

  const auto& rows = model_layout.allocation_rows();
  tensor_block_bytes_.reserve(rows.size());
  tensor_counts_.reserve(rows.size());
  for (const auto& row : rows) {
    if (row.role() == KVCacheTensorRole::INDEX) {
      CHECK_EQ(row.dtype(), torch::kBFloat16)
          << "Virtual memory indexer cache requires BF16";
      CHECK_EQ(row.rows_per_unit(), 1)
          << "Virtual memory does not support sharded indexer cache";
    }
    // An unowned INDEX row must not change the common page alignment.
    if (row.layers().empty()) {
      continue;
    }
    if (placement(row.role()) == CachePlacement::RESIDENT) {
      resident_bytes_ += row.bytes_per_unit_across_layers() *
                         capacity.num_linear_state_blocks();
      continue;
    }
    const int64_t bytes = row.bytes_per_unit();
    CHECK_GT(bytes, 0) << "Virtual cache block must have positive size for "
                       << row.role().to_string();
    tensor_block_bytes_.emplace_back(static_cast<size_t>(bytes));
    tensor_counts_.emplace_back(row.layers().size());
  }
}

void VmmKVLayout::append(VmmKVLayout layout) {
  resident_bytes_ += layout.resident_bytes_;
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

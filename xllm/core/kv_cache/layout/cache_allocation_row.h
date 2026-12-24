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

#include <glog/logging.h>
#include <torch/types.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "core/kv_cache/block/block.h"
#include "core/kv_cache/layout/kv_cache_tensor_role.h"

namespace xllm {

// Pinned to KVCacheAllocation.Storage.Packing on the worker wire.
enum class CachePacking : int8_t {
  PLAIN = 0,
  NZ = 1,
  MLA_C8 = 2,
  MLA_CONCAT = 3,
  KPOOL = 4,
  MERGED_STATE = 5,
};

// A view narrows the last dimension in elements and retains the parent strides.
struct CacheTensorView {
  KVCacheTensorRole role;
  int64_t offset;
  int64_t width;
};

// One contiguous tensor per owning layer. One logical block or sequence slot
// can address several physical rows (sharded indices or SSM checkpoints).
class CacheAllocationRow final {
 public:
  CacheAllocationRow(BlockType pool,
                     KVCacheTensorRole role,
                     std::vector<int32_t> layers,
                     std::vector<int64_t> shape,
                     torch::ScalarType dtype,
                     int64_t rows_per_unit = 1,
                     CachePacking packing = CachePacking::PLAIN,
                     std::vector<CacheTensorView> views = {})
      : pool_(pool),
        role_(role),
        layers_(std::move(layers)),
        shape_(std::move(shape)),
        dtype_(dtype),
        rows_per_unit_(rows_per_unit),
        packing_(packing),
        views_(std::move(views)),
        row_stride_bytes_(torch::elementSize(dtype)) {
    for (const int64_t dim : shape_) {
      const bool overflow =
          __builtin_mul_overflow(row_stride_bytes_, dim, &row_stride_bytes_);
      CHECK(!overflow) << "Cache row size overflow for " << role_.to_string();
    }
  }

  BlockType pool() const { return pool_; }
  KVCacheTensorRole role() const { return role_; }
  const std::vector<int32_t>& layers() const { return layers_; }
  const std::vector<int64_t>& shape() const { return shape_; }
  torch::ScalarType dtype() const { return dtype_; }
  int64_t rows_per_unit() const { return rows_per_unit_; }
  CachePacking packing() const { return packing_; }
  const std::vector<CacheTensorView>& views() const { return views_; }
  // NZ padding is already part of the physical shape.
  int64_t alignment_elements() const {
    return packing_ == CachePacking::NZ ? shape_.back() : 1;
  }
  int64_t row_stride_bytes() const { return row_stride_bytes_; }
  int64_t bytes_per_unit() const { return rows_per_unit_ * row_stride_bytes_; }

  int64_t bytes_per_unit_across_layers() const {
    return bytes_per_unit() * static_cast<int64_t>(layers_.size());
  }

  std::vector<int64_t> bind(int64_t units) const {
    std::vector<int64_t> dims;
    dims.reserve(shape_.size() + 1);
    dims.emplace_back(units * rows_per_unit_);
    dims.insert(dims.end(), shape_.begin(), shape_.end());
    return dims;
  }

 private:
  BlockType pool_;
  KVCacheTensorRole role_;
  std::vector<int32_t> layers_;
  std::vector<int64_t> shape_;
  torch::ScalarType dtype_;
  int64_t rows_per_unit_;
  CachePacking packing_;
  std::vector<CacheTensorView> views_;
  int64_t row_stride_bytes_;
};

}  // namespace xllm

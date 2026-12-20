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

#include "core/kv_cache/layout/kv_cache_allocation.h"

namespace xllm {

bool KVCacheAllocation::can_bind_draft(
    const KVCacheAllocation& candidate) const {
  const auto& other = candidate.shape;
  if (other.shared_slab_count() != 0 ||
      shape.shared_draft_layers() != other.shared_draft_layers() ||
      shape.has_grouped_cache_layout() != other.has_grouped_cache_layout() ||
      shape.key_cache_shape().front() != other.key_cache_shape().front()) {
    return false;
  }
  if (shape.shared_slab_count() > 0) {
    // Static draft tensors are views into the target arena. Their rows must
    // fit the reserved Full banks, even when the head dimensions differ.
    if (shape.shared_draft_layers() != candidate.layout->num_layers() ||
        other.has_conv_cache_shape() || other.has_index_cache_shape() ||
        !other.has_value_cache_shape() ||
        candidate.layout->enable_kv_cache_quant() ||
        layout->kv_dtype() != candidate.layout->kv_dtype() ||
        layout->block_size() != candidate.layout->block_size()) {
      return false;
    }
    const auto row_bytes =
        layout->find_standard_row(KVCacheTensorRole::KEY)->row_stride_bytes();
    return candidate.layout->find_standard_row(KVCacheTensorRole::KEY)
                   ->row_stride_bytes() == row_bytes &&
           candidate.layout->find_standard_row(KVCacheTensorRole::VALUE)
                   ->row_stride_bytes() == row_bytes;
  }
  if (shape.shared_draft_layers() != 0) {
    return false;
  }
  if (shape.has_grouped_cache_layout()) {
    return layout->grouped_kv_reuse() == candidate.layout->grouped_kv_reuse() &&
           shape.key_cache_shape() == other.key_cache_shape();
  }
  return !other.has_kpool_tail_shape() ||
         (shape.has_kpool_tail_shape() &&
          shape.kpool_tail_shape().front() == other.kpool_tail_shape().front());
}

}  // namespace xllm

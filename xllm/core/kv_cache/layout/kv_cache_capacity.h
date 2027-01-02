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

#include <cstdint>
#include <memory>

#include "common/macros.h"
#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/cache_partition.h"

namespace xllm {

class ModelCacheLayout;

class KVCacheCapacity final {
 public:
  // Validated model contents precede budgeting and survive capacity planning.
  PROPERTY(std::shared_ptr<const ModelCacheLayout>, model_layout);
  PROPERTY(int64_t, n_blocks) = 0;
  // Logical IDs are independent of the shared arena's physical slabs.
  PROPERTY(int64_t, shared_slot_bytes) = 0;
  int64_t shared_slab_count() const {
    return shared_slot_bytes_ ? cache_size_in_bytes_ / shared_slot_bytes_ : 0;
  }
  PROPERTY(int64_t, shared_draft_layers) = 0;
  PROPERTY(int64_t, cache_size_in_bytes) = 0;
  PROPERTY(int64_t, block_size) = 0;
  // Logical blocks cover block_size * kv_split_size tokens. Resolved from the
  // instance topology before estimating capacity or constructing tensor shapes.
  PROPERTY(int32_t, kv_split_size) = 1;

  PROPERTY(KPoolCacheLayout, kpool_layout) = default_kpool_layout();
  PROPERTY(int64_t, kpool_tail_len) = 0;

  // for index cache
  PROPERTY(bool, enable_indexer_cache_quant) = false;

  // for linear attention
  PROPERTY(int64_t, linear_cache_size_in_bytes) = 0;
  PROPERTY(int64_t, linear_conv_state_len) = 0;
  PROPERTY(int64_t, linear_ssm_checkpoint_stride) = 1;
  PROPERTY(int64_t, num_linear_state_blocks) = 0;

  void update_history_block_counts(int64_t blocks);
  PROPERTY(int64_t, swa_count) = 0;
  PROPERTY(int64_t, c1_count) = 0;
  PROPERTY(int64_t, c2_count) = 0;
  PROPERTY(int64_t, c4_count) = 0;
  PROPERTY(int64_t, c128_count) = 0;
};

}  // namespace xllm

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
#include <optional>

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
  PROPERTY(int64_t, shared_slab_count) = 0;
  PROPERTY(int64_t, shared_draft_layers) = 0;
  PROPERTY(int64_t, shared_min_slab_count) = 0;
  PROPERTY(int64_t, shared_reserved_slab_count) = 0;
  PROPERTY(uint32_t, shared_linear_state_slots) = 1;
  PROPERTY(int64_t, cache_size_in_bytes) = 0;
  PROPERTY(int64_t, block_size) = 0;
  // Logical blocks cover block_size * kv_split_size tokens. Resolved from the
  // instance topology before estimating capacity or constructing tensor shapes.
  PROPERTY(int32_t, kv_split_size) = 1;
  PROPERTY(int64_t, slot_size) = 0;

  PROPERTY(KPoolCacheLayout, kpool_layout) = default_kpool_layout();
  PROPERTY(int64_t, kpool_tail_len) = 0;
  PROPERTY(int64_t, kpool_tail_slot_size) = 0;

  // for index cache
  PROPERTY(int64_t, index_slot_size) = 0;
  PROPERTY(int64_t, index_block_bytes) = 0;
  PROPERTY(int64_t, num_indexer_layers) = 0;
  PROPERTY(bool, enable_indexer_cache_quant) = false;

  // MLA SFA C8: KV cache is packed (int8 nope + bf16 rope + fp32 scale) in a
  // single byte tensor. Consumed by KVCacheShape to switch to the 656B layout.
  PROPERTY(bool, enable_mla_kv_cache_quant) = false;

  // for kv cache quantization scale cache
  PROPERTY(int64_t, scale_slot_size) = 0;
  // Explicit Full K/V storage dtype when it differs from the model dtype
  // without allocating per-token scale components.
  PROPERTY(std::optional<CacheScalarType>, full_kv_dtype);

  // for linear attention
  PROPERTY(int64_t, linear_slot_size) = 0;
  PROPERTY(int64_t, linear_cache_size_in_bytes) = 0;
  PROPERTY(int64_t, linear_conv_state_len) = 0;
  PROPERTY(int64_t, linear_ssm_checkpoint_stride) = 1;
  PROPERTY(int64_t, n_layers) = 0;
  PROPERTY(int64_t, num_linear_state_blocks) = 0;
  PROPERTY(int64_t, num_full_attention_layers) = 0;
  PROPERTY(int64_t, num_linear_attention_layers) = 0;

  PROPERTY(int64_t, swa_count) = 0;
  PROPERTY(int64_t, c1_count) = 0;
  PROPERTY(int64_t, c2_count) = 0;
  PROPERTY(int64_t, c4_count) = 0;
  PROPERTY(int64_t, c128_count) = 0;
};

}  // namespace xllm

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

#include "core/kv_cache/storage/kv_cache_create_options.h"

#include "core/kv_cache/layout/model_cache_layout.h"
#include "core/kv_cache/layout/vmm_kv_layout.h"
#include "core/kv_cache/storage/host_cache_layout.h"

namespace xllm {

KVCacheCreateOptions::KVCacheCreateOptions(const ModelCacheLayout& layout)
    : dtype_(layout.full_kv_dtype() == CacheScalarType::FLOAT8_E4M3FN
                 ? torch::kFloat8_e4m3fn
                 : layout.dtype()),
      conv_dtype_(layout.dtype()),
      ssm_dtype_(layout.ssm_dtype()),
      num_layers_(layout.num_layers()),
      linear_layer_ids_(layout.linear_layers()),
      enable_indexer_cache_(layout.enable_indexer_cache()),
      use_npu_nz_layout_(layout.use_npu_nz_layout()),
      grouped_cache_(layout.is_grouped()),
      grouped_kv_reuse_(layout.grouped_kv_reuse()),
      enable_kv_cache_quant_(layout.enable_kv_cache_quant()),
      mla_packed_c8_(layout.enable_mla_kv_cache_quant()),
      enable_indexer_cache_quant_(layout.enable_indexer_cache_quant()),
      block_size_(layout.block_size()),
      head_dim_(layout.head_dim()),
      index_head_dim_(layout.index_head_dim()),
      resolved_kv_dtype_(layout.kv_dtype()),
      resolved_index_dtype_(layout.index_dtype()),
      resolved_index_scale_dtype_(layout.index_scale_dtype()) {
  if (grouped_cache_) {
    compress_ratios_ = layout.history_ratios();
    decoder_swa_start_layer_ = layout.cache_tables().decoder_swa_start_layer();
    window_blocks_per_checkpoint_ = host_window_blocks_per_checkpoint(layout);
  } else if (enable_indexer_cache_) {
    indexer_cache_enabled_layers_ = layout.indexer_layer_mask();
  }
}

CachePlacement KVCacheCreateOptions::placement(KVCacheTensorRole role) const {
  if (enable_vmm_kvcache_) {
    return VmmKVLayout::placement(role);
  }
  return static_layout_ ? CachePlacement::SHARED_SLAB
                        : CachePlacement::RESIDENT;
}

torch::ScalarType KVCacheCreateOptions::kv_dtype() const {
  return resolved_kv_dtype_.value_or(
      mla_packed_c8_ || enable_kv_cache_quant_ ? torch::kChar : dtype_);
}

torch::ScalarType KVCacheCreateOptions::index_dtype() const {
  return resolved_index_dtype_.value_or(
      enable_indexer_cache_quant_ ? torch::kChar : dtype_);
}

torch::ScalarType KVCacheCreateOptions::index_scale_dtype() const {
#if defined(USE_NPU)
  return resolved_index_scale_dtype_.value_or(torch::kFloat16);
#else
  return resolved_index_scale_dtype_.value_or(
      grouped_kv_reuse_ ? torch::kFloat16 : torch::kFloat32);
#endif
}

}  // namespace xllm

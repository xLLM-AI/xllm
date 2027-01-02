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

#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/common/macros.h"
#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/storage/kv_tensor_allocator.h"

namespace xllm {

class LinearStateSlotTable;
class StaticKVLayout;
class ModelCacheLayout;

class KVCacheCreateOptions final {
 public:
  KVCacheCreateOptions() = default;
  explicit KVCacheCreateOptions(const ModelCacheLayout& layout);

  PROPERTY(torch::Device, device) = torch::Device(torch::kCPU);
  CachePlacement placement(KVCacheTensorRole role) const;

  // Legacy cache dtype; layout-bound construction resolves each tensor role.
  PROPERTY(torch::ScalarType, dtype) = torch::kBFloat16;
  torch::ScalarType kv_dtype() const;
  torch::ScalarType index_dtype() const;
  torch::ScalarType index_scale_dtype() const;
  // Conv state normally shares the KV dtype. Compressed KV keeps the model
  // dtype here.
  PROPERTY(std::optional<torch::ScalarType>, conv_dtype);
  // ssm dtype for linear attention layers
  PROPERTY(torch::ScalarType, ssm_dtype) = torch::kBFloat16;
  PROPERTY(double, host_blocks_factor) = 0.0;
  PROPERTY(int64_t, num_layers) = 0;
  PROPERTY(std::vector<int32_t>, linear_layer_ids);
  // model_id is required for VirtualMemory mode.
  PROPERTY(std::string, model_id);
  PROPERTY(bool, enable_vmm_kvcache) = false;
  PROPERTY(bool, enable_indexer_cache) = false;
  PROPERTY(bool, use_npu_nz_layout) = false;
  PROPERTY(bool, grouped_cache) = false;
  PROPERTY(bool, grouped_kv_reuse) = false;
  bool enable_linear_attention() const { return !linear_layer_ids_.empty(); }
  // Empty keeps the legacy full allocation. Otherwise false means that the
  // layer holds no blocks of its own and instead views the shared layerwise
  // scratch cache.
  PROPERTY(std::vector<bool>, layer_cache_owned);
  // Empty keeps the legacy all-layer behavior. Otherwise each entry controls
  // whether that layer owns indexer cache tensors.
  PROPERTY(std::vector<bool>, indexer_cache_enabled_layers);
  PROPERTY(bool, enable_kv_cache_quant) = false;
  PROPERTY(std::shared_ptr<KVTensorAllocator>, tensor_allocator);
  PROPERTY(std::shared_ptr<const StaticKVLayout>, static_layout);
  PROPERTY(bool, shared_draft_cache) = false;
  PROPERTY(std::shared_ptr<LinearStateSlotTable>, linear_state_slot_table);
  PROPERTY(std::shared_ptr<LinearStateSlotTable>, full_block_slot_table);

  // Packed NoPE, RoPE and scale bytes share one physical K/V tensor.
  PROPERTY(bool, mla_packed_c8) = false;
#if defined(USE_NPU)
  PROPERTY(bool, enable_kv_cache_huge_page_allocator) = false;
#endif
  PROPERTY(bool, enable_indexer_cache_quant) = false;

  // DeepSeek V4 cache allocation metadata.
  PROPERTY(int64_t, block_size) = 0;
  PROPERTY(int64_t, head_dim) = 0;
  PROPERTY(int64_t, index_head_dim) = 0;
  // Non-owners have no history allocation, even when they compute new top-k.
  PROPERTY(std::vector<int32_t>, compress_ratios);
  std::optional<int32_t> decoder_swa_start_layer() const {
    return decoder_swa_start_layer_;
  }
  PROPERTY(int64_t, window_blocks_per_checkpoint) = 1;

 private:
  std::optional<int32_t> decoder_swa_start_layer_;

  // Standalone callers still derive storage types from dtype and legacy flags.
  std::optional<torch::ScalarType> resolved_kv_dtype_;
  std::optional<torch::ScalarType> resolved_index_dtype_;
  std::optional<torch::ScalarType> resolved_index_scale_dtype_;
};

}  // namespace xllm

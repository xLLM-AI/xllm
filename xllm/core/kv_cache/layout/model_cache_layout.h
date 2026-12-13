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
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/common/types.h"
#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/paged_cache_partition.h"
#include "core/kv_cache/layout/recurrent_cache_partition.h"
#include "framework/model/model_args.h"

namespace xllm {

// SFA C8 packed-row constants. One physical row per token holds
// [int8 nope | bf16 rope | fp32 per-tile scale]; kernel fixes tile=128 and
// dequant scale as fp32. Shared by kv_cache_shape.cpp, kv_cache_estimation.cpp,
// and the Python write path so the layout stays byte-identical everywhere.
struct MlaPackedC8Layout {
  static constexpr int64_t kTileSize = 128;         // fixed by kernel
  static constexpr int64_t kRopeElementBytes = 2;   // bf16
  static constexpr int64_t kScaleElementBytes = 4;  // fp32
};

// Physical bytes per token for packed SFA C8 main KV storage.
inline int64_t mla_packed_c8_row_bytes(int64_t kv_lora_rank,
                                       int64_t qk_rope_head_dim) {
  CHECK_EQ(kv_lora_rank % MlaPackedC8Layout::kTileSize, 0)
      << "kv_lora_rank must be a multiple of the SFA C8 tile size ("
      << MlaPackedC8Layout::kTileSize << ").";
  return kv_lora_rank +
         MlaPackedC8Layout::kRopeElementBytes * qk_rope_head_dim +
         MlaPackedC8Layout::kScaleElementBytes *
             (kv_lora_rank / MlaPackedC8Layout::kTileSize);
}

// Keep cache allocation and budget estimation on the same physical geometry.
inline int64_t get_kv_cache_storage_head_dim(const ModelArgs& model_args) {
  const int64_t physical_dim = model_args.kv_cache_storage_head_dim();
  CHECK_GE(physical_dim, 0);
  CHECK(physical_dim == 0 || physical_dim >= model_args.head_dim());
  return physical_dim == 0 ? model_args.head_dim() : physical_dim;
}

// Model and placement choices available before any cache capacity is selected.
struct CacheLayoutOptions {
  torch::ScalarType dtype = torch::kBFloat16;
  std::string kv_cache_dtype = "auto";
  std::string indexer_cache_dtype = "auto";
  std::optional<KPoolCacheLayout> kpool_layout;
  int64_t block_size = 0;
  int32_t kv_split_size = 1;
  int64_t world_size = 1;
  std::optional<int64_t> n_local_kv_heads;
  std::optional<int64_t> n_local_linear_k_heads;
  std::optional<int64_t> n_local_linear_v_heads;
  int64_t num_speculative_tokens = 0;
  bool is_draft_engine = false;
  bool enable_prefix_cache = false;
  // Physical format is independent of draft prefix-reuse eligibility.
  bool use_npu_nz_layout = false;
  // Explicit storage metadata used by shape-only boundary callers.
  std::optional<bool> mla_packed_c8;
  std::optional<int64_t> linear_conv_state_len;
  std::optional<int64_t> linear_ssm_checkpoint_stride;
  std::optional<int64_t> kpool_tail_len;
  InstanceRole instance_role = InstanceRole::DEFAULT;
};

// Validated model cache contents and physical costs per logical unit. Capacity
// selection consumes these costs; neither layer ownership nor packing depends
// on a previously allocated tensor shape or pool count.
class ModelCacheLayout final {
 public:
  ModelCacheLayout(const ModelArgs& model_args,
                   const CacheLayoutOptions& options);

  // Shape-only callers supply already selected state lengths and packing.
  // They share the geometry rules without requesting a capacity estimate.
  static ModelCacheLayout for_storage(const ModelArgs& model_args,
                                      const CacheLayoutOptions& options);

  CacheTensorLayoutContext tensor_layout_context(int32_t tp_rank,
                                                 int32_t tp_size) const;
  const std::string& fingerprint() const { return fingerprint_; }

  ModelCacheLayout with_kpool_tail_len(int64_t tail_tokens) const;
  int64_t grouped_block_bytes(const PagedCachePartition& partition) const;
  int32_t prefix_checkpoint_ratio() const { return prefix_checkpoint_ratio_; }
  int64_t budget_sliding_window() const { return budget_sliding_window_; }
  int64_t num_layers() const { return num_layers_; }
  torch::ScalarType dtype() const { return dtype_; }
  torch::ScalarType kv_dtype() const { return kv_dtype_; }
  torch::ScalarType index_dtype() const { return index_dtype_; }
  torch::ScalarType index_scale_dtype() const { return index_scale_dtype_; }
  torch::ScalarType ssm_dtype() const { return ssm_dtype_; }
  bool enable_mla() const { return enable_mla_; }
  int64_t linear_key_head_dim() const { return linear_key_head_dim_; }
  int64_t linear_value_head_dim() const { return linear_value_head_dim_; }
  int64_t block_size() const { return block_size_; }
  int32_t kv_split_size() const { return kv_split_size_; }
  int64_t n_local_kv_heads() const { return n_local_kv_heads_; }
  int64_t n_local_linear_k_heads() const { return n_local_linear_k_heads_; }
  int64_t n_local_linear_v_heads() const { return n_local_linear_v_heads_; }
  const std::vector<int32_t>& full_layers() const { return full_layers_; }
  const std::vector<int32_t>& linear_layers() const { return linear_layers_; }
  const std::vector<int32_t>& indexer_layers() const { return indexer_layers_; }
  const std::optional<PagedCachePartition>& paged_partition() const {
    return paged_partition_;
  }
  const std::vector<PagedCachePartition>& grouped_partitions() const {
    return grouped_partitions_;
  }
  const std::optional<RecurrentCachePartition>& recurrent_partition() const {
    return recurrent_partition_;
  }
  bool is_grouped() const { return grouped_cache_; }
  bool grouped_kv_reuse() const { return grouped_kv_reuse_; }
  bool use_npu_nz_layout() const { return use_npu_nz_layout_; }
  bool enable_linear_attention() const { return enable_linear_attention_; }
  bool enable_indexer_cache() const { return enable_indexer_cache_; }
  bool enable_kv_cache_quant() const { return enable_kv_cache_quant_; }
  bool enable_kpool_cache() const { return enable_kpool_cache_; }
  KPoolCacheLayout storage_kpool_layout() const {
    return enable_kpool_cache_ ? kpool_layout_ : KPoolCacheLayout::PACKED;
  }
  int64_t head_dim() const { return head_dim_; }
  int64_t index_head_dim() const { return index_head_dim_; }
  const std::vector<int32_t>& compress_ratios() const {
    return compress_ratios_;
  }
  const std::vector<int32_t>& kv_source_layer_ids() const {
    return kv_source_layer_ids_;
  }
  const std::vector<bool>& indexer_cache_enabled_layers() const {
    return indexer_cache_enabled_layers_;
  }
  const std::vector<int64_t>& key_block_shape() const {
    return key_block_shape_;
  }
  const std::optional<std::vector<int64_t>>& value_block_shape() const {
    return value_block_shape_;
  }
  const std::optional<std::vector<int64_t>>& index_block_shape() const {
    return index_block_shape_;
  }
  const std::optional<std::vector<int64_t>>& index_scale_block_shape() const {
    return index_scale_block_shape_;
  }
  const std::optional<std::vector<int64_t>>& conv_state_shape() const {
    return conv_state_shape_;
  }
  const std::optional<std::vector<int64_t>>& ssm_state_shape() const {
    return ssm_state_shape_;
  }
  const std::optional<std::vector<int64_t>>& kpool_tail_state_shape() const {
    return kpool_tail_state_shape_;
  }
  int64_t index_block_multiplier() const { return index_block_multiplier_; }
  std::optional<CacheScalarType> full_kv_dtype() const {
    return full_kv_dtype_;
  }
  int64_t slot_size() const { return slot_size_; }
  int64_t scale_slot_size() const { return scale_slot_size_; }
  int64_t index_slot_size() const { return index_slot_size_; }
  int64_t index_block_bytes() const { return index_block_bytes_; }
  int64_t linear_slot_size() const { return linear_slot_size_; }
  int64_t linear_conv_state_len() const { return linear_conv_state_len_; }
  int64_t linear_ssm_checkpoint_stride() const {
    return linear_ssm_checkpoint_stride_;
  }
  int64_t kpool_tail_len() const { return kpool_tail_len_; }
  int64_t kpool_tail_slot_size() const { return kpool_tail_slot_size_; }
  int64_t conv_row_bytes() const { return conv_row_bytes_; }
  int64_t ssm_row_bytes() const { return ssm_row_bytes_; }
  KPoolCacheLayout kpool_layout() const { return kpool_layout_; }
  bool enable_indexer_cache_quant() const {
    return enable_indexer_cache_quant_;
  }
  bool enable_mla_kv_cache_quant() const { return enable_mla_kv_cache_quant_; }

 private:
  ModelCacheLayout(const ModelArgs& model_args,
                   const CacheLayoutOptions& options,
                   bool geometry_only);
  void initialize_storage_geometry(const ModelArgs& model_args);
  void initialize_state_lengths(const ModelArgs& model_args,
                                const CacheLayoutOptions& options);
  void initialize_costs();
  int64_t num_layers_ = 0;
  torch::ScalarType dtype_;
  torch::ScalarType kv_dtype_;
  torch::ScalarType index_dtype_;
  torch::ScalarType index_scale_dtype_;
  torch::ScalarType ssm_dtype_;
  bool enable_mla_;
  int64_t linear_key_head_dim_;
  int64_t linear_value_head_dim_;
  int64_t block_size_;
  int32_t kv_split_size_;
  int64_t n_local_kv_heads_;
  int64_t n_local_linear_k_heads_;
  int64_t n_local_linear_v_heads_;
  int64_t index_head_dim_ = 0;
  int64_t head_dim_ = 0;
  bool grouped_cache_ = false;
  bool grouped_kv_reuse_ = false;
  bool use_npu_nz_layout_ = false;
  bool enable_linear_attention_ = false;
  bool enable_indexer_cache_ = false;
  bool enable_kv_cache_quant_ = false;
  bool enable_kpool_cache_ = false;
  std::vector<int32_t> compress_ratios_;
  std::vector<int32_t> kv_source_layer_ids_;
  std::vector<bool> indexer_cache_enabled_layers_;
  std::vector<int64_t> key_block_shape_;
  std::optional<std::vector<int64_t>> value_block_shape_;
  std::optional<std::vector<int64_t>> index_block_shape_;
  std::optional<std::vector<int64_t>> index_scale_block_shape_;
  std::optional<std::vector<int64_t>> conv_state_shape_;
  std::optional<std::vector<int64_t>> ssm_state_shape_;
  std::optional<std::vector<int64_t>> kpool_tail_state_shape_;
  int64_t index_block_multiplier_ = 1;
  CacheTensorLayoutContext tensor_layout_context_;
  std::string fingerprint_;
  int64_t budget_sliding_window_ = 0;
  int32_t prefix_checkpoint_ratio_ = 0;
  std::unordered_map<int32_t, int64_t> grouped_block_bytes_;
  std::vector<int32_t> full_layers_;
  std::vector<int32_t> linear_layers_;
  std::vector<int32_t> indexer_layers_;
  std::optional<PagedCachePartition> paged_partition_;
  std::vector<PagedCachePartition> grouped_partitions_;
  std::optional<RecurrentCachePartition> recurrent_partition_;
  int64_t slot_size_ = 0;
  int64_t scale_slot_size_ = 0;
  int64_t index_slot_size_ = 0;
  int64_t index_block_bytes_ = 0;
  int64_t linear_slot_size_ = 0;
  int64_t linear_conv_state_len_ = 0;
  int64_t linear_ssm_checkpoint_stride_ = 1;
  int64_t kpool_tail_len_ = 0;
  int64_t kpool_tail_slot_size_ = 0;
  int64_t conv_row_bytes_ = 0;
  int64_t ssm_row_bytes_ = 0;
  KPoolCacheLayout kpool_layout_ = KPoolCacheLayout::PACKED;
  bool enable_indexer_cache_quant_ = false;
  bool enable_mla_kv_cache_quant_ = false;
  std::optional<CacheScalarType> full_kv_dtype_;
};

std::vector<bool> resolve_indexer_cache_enabled_layers(
    const ModelArgs& model_args);

}  // namespace xllm

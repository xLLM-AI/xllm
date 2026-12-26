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
#include <vector>

#include "core/kv_cache/layout/cache_allocation_row.h"
#include "core/kv_cache/layout/cache_layout_types.h"
#include "core/kv_cache/layout/cache_table_layout.h"
#include "core/kv_cache/layout/paged_cache_partition.h"
#include "core/kv_cache/layout/recurrent_cache_partition.h"
#include "core/platform/platform.h"
#include "framework/model/model_args.h"

namespace xllm {

// SFA C8 packed-row constants. One physical row per token holds
// [int8 nope | bf16 rope | fp32 per-tile scale]; kernel fixes tile=128 and
// dequant scale as fp32. The physical row must match the Python write path.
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

// Model and placement choices available before any cache capacity is selected.
struct CacheLayoutOptions {
  torch::ScalarType dtype = torch::kBFloat16;
  std::string kv_cache_dtype = "auto";
  std::string indexer_cache_dtype = "auto";
  std::optional<KPoolCacheLayout> kpool_layout;
  int64_t block_size = 0;
  int32_t kv_split_size = 1;
  CacheNamespace cache_namespace = CacheNamespace::MAIN;
  int32_t layerwise_split_size = 1;
  int64_t world_size = 1;
  std::optional<int64_t> n_local_kv_heads;
  std::optional<int64_t> n_local_linear_k_heads;
  std::optional<int64_t> n_local_linear_v_heads;
  int64_t num_speculative_tokens = 0;
  bool enable_prefix_cache = false;
  // Physical format is independent of draft prefix-reuse eligibility.
  bool use_npu_nz_layout = false;
  // Explicit storage metadata used by shape-only boundary callers.
  std::optional<bool> mla_packed_c8;
  std::optional<int64_t> linear_conv_state_len;
  std::optional<int64_t> linear_ssm_checkpoint_stride;
  std::optional<int64_t> kpool_tail_len;
};

// Layer IDs are local to the adapted model. A top-k producer need not own
// index storage: V4.1 reindex layers read the preceding KV producer's keys.
struct LayerCacheLayout {
  std::optional<int32_t> kv_source;
  std::optional<int32_t> topk_source;
  bool owns_index = false;
  bool reindex = false;
  // Only a grouped history owner has a nonzero ratio here.
  int32_t history_ratio = 0;
  // Recurrent states are replicated across layerwise split ranks.
  std::optional<int32_t> owner_rank;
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

  int64_t grouped_block_bytes(const PagedCachePartition& partition) const;
  int32_t prefix_checkpoint_ratio() const {
    return layer_table_.prefix_checkpoint_ratio();
  }
  int64_t budget_sliding_window() const { return budget_sliding_window_; }
  int64_t num_layers() const { return layer_table_.size(); }
  torch::ScalarType dtype() const { return dtype_; }
  torch::ScalarType kv_dtype() const { return kv_dtype_; }
  torch::ScalarType index_dtype() const { return index_dtype_; }
  torch::ScalarType index_scale_dtype() const {
    return Platform::is_npu() || grouped_kv_reuse_ ? torch::kFloat16
                                                   : torch::kFloat32;
  }
  torch::ScalarType ssm_dtype() const { return ssm_dtype_; }
  bool enable_mla() const { return enable_mla_; }
  int64_t linear_key_head_dim() const { return linear_key_head_dim_; }
  int64_t linear_value_head_dim() const { return linear_value_head_dim_; }
  int64_t block_size() const { return block_size_; }
  int32_t kv_split_size() const { return kv_split_size_; }
  int32_t layerwise_split_size() const { return layer_table_.split_size(); }
  const LayerCacheLayout& layer(int32_t id) const {
    return layer_table_.layer(id);
  }
  const std::vector<int32_t>& full_layers() const {
    return layer_table_.full_layers();
  }
  const std::vector<int32_t>& linear_layers() const {
    return layer_table_.linear_layers();
  }
  const std::vector<int32_t>& indexer_layers() const {
    return layer_table_.indexer_layers();
  }

  // Empty masks preserve the allocator's unsplit or all-layers convention.
  std::vector<bool> layer_mask_for_rank(int32_t rank) const;
  std::vector<bool> full_layer_mask() const;
  std::vector<bool> indexer_layer_mask() const;
  std::vector<int32_t> history_ratios() const;

  const std::optional<PagedCachePartition>& paged_partition() const {
    return paged_partition_;
  }
  const CacheTableLayout& cache_tables() const { return cache_tables_; }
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
  const std::vector<CacheAllocationRow>& allocation_rows() const {
    return allocation_rows_;
  }
  int64_t bytes_per_unit(BlockType pool) const;
  // Standard layouts have at most one physical tensor for each role.
  const CacheAllocationRow* find_standard_row(KVCacheTensorRole role) const;
  std::optional<CacheScalarType> full_kv_dtype() const {
    return full_kv_dtype_;
  }
  int64_t slot_size() const { return slot_size_; }
  int64_t scale_slot_size() const { return scale_slot_size_; }
  int64_t index_slot_size() const { return index_slot_size_; }
  int64_t index_block_bytes() const { return index_block_bytes_; }
  int64_t qsa_block_bytes() const { return qsa_block_bytes_; }
  int64_t ple_slot_bytes() const { return ple_slot_bytes_; }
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
  class LayerCacheTable final {
   public:
    LayerCacheTable(const ModelArgs& args,
                    CacheNamespace cache_namespace,
                    int32_t layerwise_split_size);

    int64_t size() const { return static_cast<int64_t>(layers_.size()); }
    const LayerCacheLayout& layer(int32_t id) const { return layers_[id]; }
    const std::vector<int32_t>& full_layers() const { return full_layers_; }
    const std::vector<int32_t>& linear_layers() const { return linear_layers_; }
    const std::vector<int32_t>& indexer_layers() const {
      return indexer_layers_;
    }
    int32_t split_size() const { return split_size_; }
    int32_t prefix_checkpoint_ratio() const { return prefix_checkpoint_ratio_; }

   private:
    void assign_indexers(const ModelArgs& args);
    void assign_history(const ModelArgs& args);

    int32_t split_size_;
    int32_t prefix_checkpoint_ratio_ = 0;
    std::vector<LayerCacheLayout> layers_;
    std::vector<int32_t> full_layers_;
    std::vector<int32_t> linear_layers_;
    std::vector<int32_t> indexer_layers_;
  };

  ModelCacheLayout(const ModelArgs& model_args,
                   const CacheLayoutOptions& options,
                   bool geometry_only);
  void initialize_allocation_rows(const ModelArgs& model_args);
  void initialize_grouped_rows();
  void initialize_state_lengths(const ModelArgs& model_args,
                                const CacheLayoutOptions& options);
  void initialize_costs();

  CacheTableLayout cache_tables_;
  LayerCacheTable layer_table_;
  torch::ScalarType dtype_;
  torch::ScalarType kv_dtype_;
  torch::ScalarType index_dtype_;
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
  std::vector<CacheAllocationRow> allocation_rows_;
  CacheTensorLayoutContext tensor_layout_context_;
  std::string fingerprint_;
  int64_t budget_sliding_window_ = 0;
  std::optional<PagedCachePartition> paged_partition_;
  std::vector<PagedCachePartition> grouped_partitions_;
  std::optional<RecurrentCachePartition> recurrent_partition_;
  int64_t slot_size_ = 0;
  int64_t scale_slot_size_ = 0;
  int64_t index_slot_size_ = 0;
  int64_t index_block_bytes_ = 0;
  int64_t qsa_block_bytes_ = 0;
  int64_t ple_slot_bytes_ = 0;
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

}  // namespace xllm

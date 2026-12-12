/* Copyright 2025-2026 The xLLM Authors.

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
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dsa_metadata.h"
#include "layers/common/kv_shard_batch_metadata.h"

#if defined(USE_CUDA) || defined(USE_MUSA)
#include <tvm/ffi/container/array.h>
namespace ffi = tvm::ffi;
#endif

#if defined(USE_NPU)
namespace xllm::layer {
class AttentionMetadata;
}
namespace xllm::kernel::npu {
class PagedAttentionTiling;
torch::Tensor batch_decode(const torch::Tensor& query,
                           const torch::Tensor& k_cache,
                           const torch::Tensor& v_cache,
                           const layer::AttentionMetadata& metadata,
                           const torch::Tensor* physical_block_table);
}  // namespace xllm::kernel::npu
namespace xllm::npu {
class AclGraphTaskUpdateContext;
}
#endif

namespace xllm {
struct AttentionHostInput;
}

namespace xllm::layer {

#if defined(USE_NPU)
struct MegaGdnPrefillIndicesKey {
  torch::Device device;
  int64_t num_slots;
  int64_t checkpoint_stride;
  std::vector<int32_t> linear_state_ids;
  std::vector<int64_t> linear_state_validity_mask;
  std::vector<int32_t> linear_state_read_ids;
};

struct MegaGdnPrefillIndicesCache {
  torch::Tensor conv_read;
  torch::Tensor conv_write;
  torch::Tensor ssm_read;
  torch::Tensor ssm_write;
  MegaGdnPrefillIndicesKey key;
};
#endif

struct KPoolBatchMetadata {
  std::vector<int32_t> q_seq_lens;
  std::vector<int32_t> kv_seq_lens;
  torch::Tensor row_batch;
  torch::Tensor query_starts;
  torch::Tensor block_table;
  torch::Tensor tail_indices;
  int64_t max_kv_len = 0;
};

#if defined(USE_CUDA) || defined(USE_MUSA)
struct PlanInfo {
  int32_t layer_id = -1;
  tvm::ffi::Array<int64_t> plan_info;
  std::string uri;
};
#endif

#if defined(USE_MUSA)
// FA3 / FlashInfer extras used by MUSA attention and graph replay:
// CPU host mirrors for plan updates (avoid D2H during capture) and optional
// shared FA3 scheduler metadata across layers.
struct Fa3AttentionMetadata {
  torch::Tensor paged_kv_indptr_host;
  torch::Tensor paged_kv_indices_host;
  torch::Tensor paged_kv_last_page_len_host;
  bool share_fa3_scheduler_metadata = false;
  mutable torch::Tensor fa3_scheduler_metadata;
};
#endif

// AttentionMetadata contains batch-level information shared across all
// attention layers. It is built once at the beginning of model forward pass and
// reused by all layers. This avoids redundant computation and memory allocation
// for metadata that is identical across layers (e.g., sequence lengths, paged
// KV cache indices, plan_info). Use
// AttentionMetadataBuilder to build instances from ModelParams.
class AttentionMetadata {
 public:
  AttentionMetadata() = default;
  explicit AttentionMetadata(
      const AttentionHostInput& host_lengths,
      torch::Tensor q_offsets = {},
      torch::Tensor kv_offsets = {},
      std::optional<int64_t> kv_len_bound = std::nullopt);

  bool queries_are_ragged() const { return layout_ != QueryLayout::DECODE; }
  const torch::Tensor& packed_kv_cu_seq_lens() const {
    static const torch::Tensor empty;
    return layout_ == QueryLayout::PACKED ? kv_cu_seq_lens : empty;
  }

#if !defined(USE_NPU)
  bool is_prefill() const { return use_ragged_kv_; }
  bool is_chunked_prefill() const { return use_paged_prefill_; }
  bool use_ragged_kv_ = false;
  bool use_paged_prefill_ = false;
  bool is_dummy = false;
  const std::vector<int32_t>& q_seq_lens_vec() const {
    static const std::vector<int32_t> empty;
    return host_query_lengths_ ? host_query_lengths_->values_ : empty;
  }
#endif
#if defined(USE_DCU) || defined(USE_MLU)
  std::string compute_dtype = "float";
#endif
#if defined(USE_DCU)
  bool use_dense_flash_attention = false;
#endif
  std::vector<std::pair<int64_t, int64_t>> padding_ranges_;

  bool has_query_tokens() const { return has_query_tokens_; }
  int64_t num_query_requests() const {
    return q_cu_seq_lens_host_ ? std::ssize(*q_cu_seq_lens_host_) - 1 : 0;
  }
  int64_t query_length(int64_t request_index) const {
    const auto& offsets = query_start_loc_host();
    return offsets[request_index + 1] - offsets[request_index];
  }
  int64_t max_query_len() const { return max_query_len_; }

  const std::vector<int32_t>& kv_seq_lens_vec() const {
    static const std::vector<int32_t> empty;
    return host_kv_lengths_ ? host_kv_lengths_->values_ : empty;
  }
  torch::Tensor kv_lengths_host_tensor() const;
  const std::vector<int64_t>& query_start_loc_host() const {
    static const std::vector<int64_t> empty;
    return q_cu_seq_lens_host_ ? *q_cu_seq_lens_host_ : empty;
  }
#if defined(USE_NPU)
  const std::vector<int64_t>& npu_kv_lengths() const;
  const std::vector<int64_t>& npu_kv_end_offsets() const;
#endif
  int64_t total_kv_len() const {
    return host_kv_lengths_ ? host_kv_lengths_->num_valid_tokens_ : 0;
  }
  int64_t max_seq_len() const {
    return kv_len_bound_.value_or(host_kv_lengths_ ? host_kv_lengths_->maximum_
                                                   : 0);
  }
  void use_query_layout(const AttentionMetadata& source);
  AttentionMetadata with_local_sequences(
      const std::vector<int32_t>& q_offsets,
      const std::vector<int32_t>& kv_lengths) const;

  torch::Tensor q_cu_seq_lens;
  torch::Tensor kv_cu_seq_lens;
  std::pair<torch::Tensor, torch::Tensor> mrope_cos_sin_;
  torch::Tensor kv_seq_lens;
  torch::Tensor q_seq_lens;

  torch::Tensor block_table;
  torch::Tensor slot_mapping;
  // Final bank-relative addresses shared by all static Full-attention layers.
  torch::Tensor shared_full_block_table;
  torch::Tensor shared_full_slot_mapping;
  // Framework-managed cache slot ids.
  torch::Tensor linear_state_indices;
  // Prepared Slots own the final read view as well as the live write view.
  torch::Tensor linear_state_read_indices;
  std::shared_ptr<const KPoolBatchMetadata> kpool_batch_metadata;
  // Cache-shard derivations are immutable batch data shared by all layers.
  std::shared_ptr<const KVShardBatchMetadata> kv_shard_batch_metadata;
  // Run prefill attention without writing key/value tensors to paged cache.
  bool prefill_without_cache = false;

  // for flashinfer
  // Index pointer for paged KV cache, similar to row_splits in ragged tensor.
  // paged_kv_indptr[i] is the start index of sequence i in paged_kv_indices,
  // paged_kv_indptr[i+1] is the end index (exclusive). paged_kv_indptr[0] = 0.
  // Shape: [batch_size + 1]. Type: int32.
  torch::Tensor paged_kv_indptr;
  // Page indices (block IDs) of the paged KV cache for all sequences.
  // Contains all block/page IDs used by all sequences, flattened into a 1D
  // array. Shape: [total_num_blocks]. Type: int32.
  torch::Tensor paged_kv_indices;
  // Number of valid entries in the last page of each sequence in the paged KV
  // cache. Since pages are fixed-size (block_size), the last page may be
  // partially filled. Shape: [batch_size]. Type: int32.
  torch::Tensor paged_kv_last_page_len;
  // FlashInfer execution plan information for attention computation.
  // Contains kernel URI and plan tensor that specifies how to execute the
  // attention kernel. Shared across the batch. The
  // plan_info tensor contains pre-computed execution parameters optimized for
  // the current batch configuration.
#if defined(USE_CUDA) || defined(USE_MUSA)
  std::shared_ptr<PlanInfo> plan_info;
#endif
  bool enable_cuda_graph = false;

  // for GDN attention
  torch::Tensor chunk_indices;
  torch::Tensor batch;
  torch::Tensor token_block_offset;
  // Per-sequence recurrent-state validity for prefill/chunked-prefill only.
  // Decode advances already-initialized states selected by linear state ids.
  torch::Tensor has_initial_states;

  // DeepSeek V4 sparse attention metadata (optional).
  // Built by DSAMetadataBuilder and shared across all layers.
  std::shared_ptr<DSAMetadata> dsa_metadata;

#if defined(USE_MUSA)
  Fa3AttentionMetadata fa3_metadata;
#endif

#if defined(USE_NPU)
  // One set per model forward, reused by every Qwen3.5 GDN prefill layer.
  mutable std::optional<MegaGdnPrefillIndicesCache> mega_gdn_prefill_indices;

  // for npu
  std::shared_ptr<npu::AclGraphTaskUpdateContext> acl_graph_task_update_context;
  bool has_paged_decode_plan() const {
    return paged_attention_tiling_ != nullptr;
  }
#endif

  bool is_causal = true;
  int64_t sliding_window() const { return sliding_window_; }

 private:
  int64_t sliding_window_ = 0;
  friend class AttentionMetadataBuilder;

  enum class QueryLayout { DECODE, PACKED, PAGED };
  QueryLayout layout_ = QueryLayout::DECODE;

  void update_host_query_offsets(std::vector<int64_t> offsets);

  std::shared_ptr<const std::vector<int64_t>> q_cu_seq_lens_host_;
  int64_t max_query_len_ = 0;
  bool has_query_tokens_ = true;

  class HostLengths final {
   public:
    explicit HostLengths(std::vector<int32_t> values);

    std::vector<int32_t> values_;
    int64_t num_valid_tokens_ = 0;
    int32_t maximum_;
#if defined(USE_NPU)
    std::vector<int64_t> npu_kv_lengths_;
    std::vector<int64_t> npu_kv_end_offsets_;
#endif
  };

#if !defined(USE_NPU)
  std::shared_ptr<const HostLengths> host_query_lengths_;
#endif
  static torch::Tensor host_lengths_tensor(
      const std::shared_ptr<HostLengths>& lengths);

  std::shared_ptr<HostLengths> host_kv_lengths_;
#if defined(USE_NPU)
  friend torch::Tensor kernel::npu::batch_decode(const torch::Tensor&,
                                                 const torch::Tensor&,
                                                 const torch::Tensor&,
                                                 const AttentionMetadata&,
                                                 const torch::Tensor*);
  torch::Tensor kv_lengths_host_cache_;
  std::shared_ptr<const kernel::npu::PagedAttentionTiling>
      paged_attention_tiling_;
#endif
  std::optional<int64_t> kv_len_bound_;
};

}  // namespace xllm::layer

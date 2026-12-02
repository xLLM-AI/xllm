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

#include <vector>

#if defined(USE_CUDA) || defined(USE_MUSA)
#include <tvm/ffi/container/array.h>
namespace ffi = tvm::ffi;
#endif

#include <memory>
#include <optional>
#include <string>

#include "core/framework/batch/batch_forward_type.h"
#include "dsa_metadata.h"
#include "layers/common/kv_shard_batch_metadata.h"

#if defined(USE_NPU)
namespace xllm::npu {
class AclGraphTaskUpdateContext;
}
#endif

namespace xllm::layer {

struct ExpandedDecodeMetadata {
  torch::Tensor kv_seq_lens;
  torch::Tensor block_table;
  torch::Tensor paged_kv_indptr;
  torch::Tensor paged_kv_indices;
  torch::Tensor paged_kv_last_page_len;
  torch::Tensor paged_attention_tiling_data;
  torch::Tensor kv_seq_lens_host;
#if defined(USE_NPU)
  std::vector<int64_t> kv_seq_lens_host_vec;
#endif
};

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
  ffi::Array<int64_t> plan_info;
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
// AttentionMetadataBuilder to build instances from ModelParamsView.
class AttentionMetadata {
 public:
  void set_query_lengths(std::vector<int32_t> lengths);
  const std::vector<int32_t>& q_seq_lens_vec() const {
    static const std::vector<int32_t> empty;
    return host_query_lengths_ ? host_query_lengths_->values_ : empty;
  }
  torch::Tensor query_lengths_host_tensor() const;
  int64_t max_query_len() const {
    return host_query_lengths_ ? host_query_lengths_->maximum_ : 0;
  }
  void use_query_layout(const AttentionMetadata& source);
  bool is_prefill() const { return batch_forward_type.is_prefill(); }
  bool is_chunked_prefill() const {
    return batch_forward_type.is_chunked_prefill() ||
           batch_forward_type.is_mixed() ||
           (batch_forward_type.is_decode() && !is_dummy && max_query_len() > 1);
  }

  torch::Tensor q_cu_seq_lens;
  torch::Tensor kv_seq_lens_host;
  // Matches q_cu_seq_lens; consumers account for any leading zero.
  std::vector<int64_t> q_cu_seq_lens_host_vec;
  torch::Tensor kv_cu_seq_lens;
  torch::Tensor kv_seq_lens;
  torch::Tensor q_seq_lens;
  std::vector<int32_t> kv_seq_lens_vec;

  torch::Tensor block_table;
  torch::Tensor slot_mapping;
  // Final bank-relative addresses shared by all static Full-attention layers.
  torch::Tensor shared_full_block_table;
  torch::Tensor shared_full_slot_mapping;
  // Framework-managed cache slot ids.
  torch::Tensor linear_state_indices;
  // Prepared Slots own the final read view as well as the live write view.
  torch::Tensor linear_state_read_indices;
  std::vector<int32_t> kpool_query_lens;
  std::shared_ptr<const KPoolBatchMetadata> kpool_batch_metadata;
  // Cache-shard derivations are immutable batch data shared by all layers.
  std::shared_ptr<const KVShardBatchMetadata> kv_shard_batch_metadata;
  int64_t max_seq_len;
  int64_t total_kv_len = 0;
  std::string compute_dtype;
  BatchForwardType batch_forward_type;
  // Run prefill attention without writing key/value tensors to paged cache.
  bool prefill_without_cache = false;
  bool is_dummy = false;
  // Whether to apply causal mask. Default: true.
  bool is_causal = true;
#if defined(USE_DCU)
  bool use_dense_flash_attention = false;
#endif

  ExpandedDecodeMetadata expanded_decode;

  // for mrope
  torch::Tensor mrope_cos;
  torch::Tensor mrope_sin;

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
  // Query/Output index pointer tensor for decode mode with tensor core.
  // Similar to row_splits in ragged tensor: cumulative sum of sequence lengths.
  // qo_indptr[i] is the start index of sequence i in the packed query/output
  // tensor, qo_indptr[i+1] is the end index (exclusive). qo_indptr[0] = 0,
  // qo_indptr[batch_size] = total_tokens. Shape: [batch_size + 1]. Type: int32.
  // Used when use_tensor_core=true. If not defined (use .defined() to check),
  // will be created internally in batch_decode.
  std::optional<torch::Tensor> qo_indptr;
  // FlashInfer execution plan information for attention computation.
  // Contains kernel URI and plan tensor that specifies how to execute the
  // attention kernel. Only updated at layer 0 (shared across all layers). The
  // plan_info tensor contains pre-computed execution parameters optimized for
  // the current batch configuration.
#if defined(USE_CUDA) || defined(USE_MUSA)
  std::shared_ptr<PlanInfo> plan_info;
#endif
  // for CUDA graph - CPU tensors for plan_info update (avoid .to(CPU) during
  // graph capture) torch::Tensor q_cu_seq_lens_host;      // Prefill mode:
  // q_cu_seq_lens on CPU torch::Tensor kv_cu_seq_lens_host;    // Prefill mode:
  // kv_cu_seq_lens on CPU torch::Tensor paged_kv_indptr_host;    // Decode
  // mode: paged_kv_indptr on CPU torch::Tensor kv_seq_lens_host;        //
  // Decode mode (tensor_core) / NPU: kv_seq_lens on CPU for CUDA graph
  bool enable_cuda_graph = false;

  // for GDN attention
  torch::Tensor chunk_indices;
  torch::Tensor batch;
  torch::Tensor token_block_offset;
  // Per-sequence recurrent-state validity for prefill/chunked-prefill only.
  // Decode advances already-initialized states selected by linear state ids.
  torch::Tensor has_initial_states;
  int32_t tot = 0;

  // custom attention mask
  torch::Tensor attn_mask;

  // DeepSeek V4 sparse attention metadata (optional).
  // Built by DSAMetadataBuilder and shared across all layers.
  std::shared_ptr<DSAMetadata> dsa_metadata;

#if defined(USE_MUSA)
  Fa3AttentionMetadata fa3_metadata;
#endif

#if defined(USE_NPU)
  int64_t sliding_window = 0;
  // One set per model forward, reused by every Qwen3.5 GDN prefill layer.
  mutable std::optional<MegaGdnPrefillIndicesCache> mega_gdn_prefill_indices;

  // for npu
  std::shared_ptr<npu::AclGraphTaskUpdateContext> acl_graph_task_update_context;
  // For ACL graph execution - fixed-address device tiling data for
  // CustomPagedAttention replay.
  torch::Tensor paged_attention_tiling_data;
  // Pre-computed attention mask for npu_fused_infer_attention.
  torch::Tensor fia_attn_mask;
  // Host vectors for npu_fused_infer_attention (kernel requires host memory).
  std::vector<int64_t> kv_cu_seq_lens_host_vec;
  // Non-cumulative per-sequence lengths for chunked_prefill mode.
  std::vector<int64_t> kv_seq_lens_host_vec;
#endif

 private:
  class HostQueryLengths final {
   public:
    explicit HostQueryLengths(std::vector<int32_t> lengths);

    std::vector<int32_t> values_;
    int32_t maximum_;
  };
  std::shared_ptr<HostQueryLengths> host_query_lengths_;
};

}  // namespace xllm::layer

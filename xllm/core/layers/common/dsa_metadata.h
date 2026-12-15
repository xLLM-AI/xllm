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

#include <glog/logging.h>
#include <torch/types.h>

#include <algorithm>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

// DSA cache type enum for DeepSeek V4 multi-cache management
enum class DSACacheType : int32_t {
  TOKEN = 0,           // block allocated by token count / ratio
  SLIDING_WINDOW = 2,  // sliding window, fixed number of blocks per seq
};

// Per-cache metadata within a layer
struct DSACacheInfo {
  int32_t group_id;    // which block manager group this cache belongs to
  DSACacheType type;   // cache type
  int32_t ratio;       // compression ratio
  int32_t block_size;  // block size for this cache
};

// Group-level info
struct DSAGroupInfo {
  DSACacheType type;
  int32_t ratio;
  int32_t block_size;
};

// DSA group registration order must match the worker-side multi_block_tables
// export order (kMultiBlockExportOrder, with absent groups skipped): sliding
// window first, then token groups C4 before C128. The metadata builders pair
// tables[m] with group_infos[m] by index, so any other order silently feeds
// every group the wrong pool's block ids. DeepSeek-V4-Pro lists compress_ratios
// 128-first, and the old first-seen order built [SWA, C128, C4], making the
// C128 group read the C4 block table. Fail at startup instead of corrupting
// the caches at runtime.
inline void check_dsa_group_export_alignment(
    const std::vector<DSAGroupInfo>& group_infos) {
  auto group_block_type = [](const DSAGroupInfo& group,
                             BlockType* out) -> bool {
    if (group.type == DSACacheType::SLIDING_WINDOW) {
      *out = BlockType::SWA;
      return true;
    }
    if (group.type == DSACacheType::TOKEN) {
      *out = group.ratio == 4 ? BlockType::C4 : BlockType::C128;
      return true;
    }
    return false;  // SEQUENCE groups have no export-order slot.
  };
  std::vector<BlockType> registered;
  registered.reserve(group_infos.size());
  for (const DSAGroupInfo& group : group_infos) {
    BlockType block_type;
    CHECK(group_block_type(group, &block_type))
        << "deepseek_v4 group with type " << static_cast<int32_t>(group.type)
        << " has no slot in kMultiBlockExportOrder";
    registered.push_back(block_type);
  }
  std::vector<BlockType> expected;
  expected.reserve(registered.size());
  for (const BlockType block_type : kMultiBlockExportOrder) {
    if (std::find(registered.begin(), registered.end(), block_type) !=
        registered.end()) {
      expected.push_back(block_type);
    }
  }
  CHECK_EQ(registered.size(), expected.size());
  for (size_t i = 0; i < registered.size(); ++i) {
    CHECK_EQ(static_cast<int32_t>(registered[i]),
             static_cast<int32_t>(expected[i]))
        << "DSA group registration order does not match the fixed "
        << "multi_block_tables export order (kMultiBlockExportOrder); group "
        << i << " would read the wrong pool's block table.";
  }
}

namespace layer {

namespace v4_cp {
// Forward-declared so this header stays independent of the npu_torch layer.
struct DeepseekV4CpContext;
}  // namespace v4_cp

struct DSACompressedAttentionMetadata {
  torch::Tensor context_lens;
  torch::Tensor block_table_for_attn;
  int64_t max_context_len = 0;
};

// DSAMetadata contains DeepSeek V4 sparse attention specific metadata,
// aligned with Python DSAMetadata(AttentionMetadata) class.
// It is built once at the beginning of model forward pass and reused by
// all layers. Use DSAMetadataBuilder to build instances from ModelParams.
struct DSAMetadata {
  // ===== Fields from Python AttentionMetadata base class =====
  // seq_lens: kv sequence lengths (context_length)
  torch::Tensor seq_lens;
  // seq_lens_q: query sequence lengths
  torch::Tensor seq_lens_q;
  // attn_mask: attention mask
  // cos_table / sin_table: base RoPE cos/sin tables
  torch::Tensor cos_table;
  torch::Tensor sin_table;
  // inverse_sin_table: precomputed -sin_table for inverse RoPE.
  torch::Tensor inverse_sin_table;

  // ===== DSA-specific fields =====
  // layer_id: current layer (Python per-layer, C++ shared across layers)
  int32_t layer_id = 0;
  // True when the metadata is consumed by ACL graph forward. Debug paths must
  // not perform host/device copies in this mode.
  bool is_acl_graph = false;

  // Prefill context-parallel plan for DeepSeek-V4, non-owning. Set by the model
  // for the duration of the layer loop and cleared afterwards; null means CP is
  // off and every path runs on full tokens.
  const v4_cp::DeepseekV4CpContext* v4_cp_context = nullptr;

  // NPU-only DSA metadata fields.
  // RoPE caches selected for the current layer's q/kv/output RoPE.
  torch::Tensor cos;
  torch::Tensor sin;
  // Global-position RoPE for the KV path under CP. `cos`/`sin` above are
  // localized to this rank's query rows, but KV/compressor/index-cache writes
  // cover all tokens and need the global table. Undefined when CP is off, in
  // which case consumers fall back to `cos`/`sin`.
  torch::Tensor kv_cos;
  torch::Tensor kv_sin;
  // RoPE caches for compressor/indexer paths, indexed by compressed positions.
  torch::Tensor c4_cos;
  torch::Tensor c4_sin;
  torch::Tensor c128_cos;
  torch::Tensor c128_sin;
  torch::Tensor start_pos;

  // Multi-manager block tables and slot mappings
  // Indexed as [layer_id][cache_idx] after expansion by build_forward_context.
  // Same-group caches share the same underlying tensor (no copy).
  std::vector<std::vector<torch::Tensor>> block_tables;
  std::vector<std::vector<torch::Tensor>> slot_mappings;

  int64_t max_query_len = 0;
  int64_t max_seq_len = 0;

  // Sequence length metadata
  // actual_seq_lengths_kv: (batch_size,) — per-seq kv context length
  torch::Tensor actual_seq_lengths_kv;
  // actual_seq_lengths_query: (batch_size+1,) — cumsum of per-seq query lengths
  //   prefill: pad(cumsum(context_length), (1,0), 0)
  //   decode:  pad(cumsum(ones(batch_size)), (1,0), 0)
  torch::Tensor actual_seq_lengths_query;
  // kv_cu_seq_lens: (batch_size+1,) — pad(cumsum(actual_seq_lengths_kv),
  // (1,0)). Built once per forward and reused by all layers so the per-layer
  // indexer metadata builder does not recompute a host-side cumsum on every DSA
  // layer.
  torch::Tensor kv_cu_seq_lens;

  // Compressed positions
  // input_positions: (total_tokens,) — token position IDs
  torch::Tensor input_positions;
  // c4_pad_positions: positions for C4 compressed RoPE
  torch::Tensor c4_pad_positions;
  // c128_pad_positions: positions for C128 compressed RoPE
  torch::Tensor c128_pad_positions;

  // Precomputed sparse/indexer metadata tensors (Python forward aligned).
  // Built once per model forward before layer iteration.
  torch::Tensor c1_metadata;
  torch::Tensor c4_metadata;
  torch::Tensor c128_metadata;
  torch::Tensor qli_metadata;
  torch::Tensor ori_sparse_indices_;
  torch::Tensor ori_topk_length_;

  // hadamard: Hadamard transform matrix
  torch::Tensor hadamard;

  // Owns the device storage for non-graph DSA metadata tensors packed into a
  // single host-to-device transfer. Individual metadata tensors may be views
  // into this buffer.
  torch::Tensor packed_metadata_buffer;

  // Host-side batch metadata for MLU small operators.
  // query_start_offsets: [0, cumsum(seq_lens_q)].
  std::vector<int64_t> query_start_offsets;
  // start_pos_vec[i] = actual_seq_lengths_kv[i] - seq_lens_q[i].
  std::vector<int64_t> start_pos_vec;
  // SWA window plan derived from start_pos_vec and model window_size.
  // swa_start_pos_vec[i] is the absolute first token retained for sequence i.
  std::vector<int64_t> swa_start_pos_vec;
  // swa_history_lens: per-sequence persisted SWA history to read before q.
  torch::Tensor swa_history_lens;
  // swa_context_lens: per-query-token local context length from swa_start.
  torch::Tensor swa_context_lens;
  int64_t swa_max_history_len = 0;
  int64_t swa_max_context_len = 0;

  // MLU-only canonical query sequence lengths consumed by DSA operators.
  // q_cu_seq_lens: (batch_size+1,) with leading 0.
  // (kv_cu_seq_lens is declared above in the general sequence-length section.)
  torch::Tensor q_cu_seq_lens;
  // kv_seq_lens / q_seq_lens: (batch_size,) per-sequence lengths.
  torch::Tensor kv_seq_lens;
  torch::Tensor q_seq_lens;
  // index_c4_seq_lens: (batch_size,) compressed kv lengths for indexer.
  torch::Tensor index_c4_seq_lens;
  int64_t index_total_c4_len = 0;
  int64_t index_max_c4_len = 0;

  // MLU-only ratio=128 compressed attention final decode inputs.
  // Built once per model forward before layer iteration.
  DSACompressedAttentionMetadata c128_attn_metadata;

  // MLU-only RoPE cos/sin tables (shared across all layers, set per forward).
  torch::Tensor compressed_cos_table;
  torch::Tensor compressed_sin_table;
  // compressed_inverse_sin_table: precomputed -compressed_sin_table.
  torch::Tensor compressed_inverse_sin_table;

  // Cache spec per layer
  // caches_info[layer_id][cache_idx] = {group_id, type, ratio, block_size}
  // Points to model-owned data; valid for the lifetime of the model.
  const std::vector<std::vector<DSACacheInfo>>* caches_info = nullptr;
};

}  // namespace layer
}  // namespace xllm

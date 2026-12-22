/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/common/types.h"
#include "core/framework/eplb/eplb_info.h"
#include "core/framework/model/seq_lens.h"
#include "core/kv_cache/block/block.h"
#include "core/platform/layer_synchronizer.h"
#if defined(USE_NPU)
#include "core/platform/npu/npu_layer_synchronizer.h"
#endif
#if defined(USE_MLU)
#include "core/platform/mlu/mlu_layer_synchronizer.h"
#endif
#if defined(USE_DCU)
#include "core/platform/dcu/dcu_layer_synchronizer.h"
#endif

#include "core/framework/batch/batch_forward_type.h"
#include "core/framework/model/mtp_topk_state.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/parallel_state/npu_dp_ep_padding.h"
#include "core/util/hash_util.h"
#include "core/util/tensor_helper.h"

namespace xllm {

template <typename Embedding>
void materialize_linear_state_indices(Embedding& embedding,
                                      const torch::Device& device) {
  if (embedding.linear_state_ids.empty()) {
    return;
  }
  if (!embedding.linear_state_indices.defined()) {
    embedding.linear_state_indices =
        make_cpu_tensor(embedding.linear_state_ids).to(device);
  }
  if (!embedding.linear_state_read_indices.defined()) {
    const auto& read_ids = embedding.linear_state_read_ids.empty()
                               ? embedding.linear_state_ids
                               : embedding.linear_state_read_ids;
    CHECK_EQ(read_ids.size(), embedding.linear_state_ids.size());
    embedding.linear_state_read_indices =
        read_ids == embedding.linear_state_ids
            ? embedding.linear_state_indices
            : make_cpu_tensor(read_ids).to(device);
  }
}

namespace npu {
struct AclGraphTaskUpdateContext;
}  // namespace npu
namespace layer {
class AttentionMetadata;
}  // namespace layer

struct AttentionHostInput final {
  std::vector<int32_t> q_cu_seq_lens{0};
  std::vector<int32_t> kv_seq_lens;
  std::vector<int32_t> kv_cu_seq_lens;
  std::vector<int32_t> new_cache_slots;
  std::vector<int32_t> kv_cache_tokens_nums;
  std::vector<int32_t> ring_cur_seqlen;
  std::vector<int32_t> ring_cache_seqlen;
  torch::Tensor block_tables;
  torch::Tensor shared_full_block_table;
  torch::Tensor shared_full_slot_mapping;
  int32_t shared_full_read_padding_page = 0;

  bool is_causal = true;
};

namespace detail {
template <typename Input>
Input attention_device_to(const Input& source, const torch::Device& device) {
  Input out;
  out.kv_seq_lens = safe_to(source.kv_seq_lens, device, true);
  out.q_cu_seq_lens = safe_to(source.q_cu_seq_lens, device, true);
  out.new_cache_slots = safe_to(source.new_cache_slots, device, true);
  out.block_tables = safe_to(source.block_tables, device, true);
  out.shared_full_block_table =
      safe_to(source.shared_full_block_table, device, true);
  out.shared_full_slot_mapping =
      safe_to(source.shared_full_slot_mapping, device, true);
  out.paged_kv_indptr = safe_to(source.paged_kv_indptr, device);
  out.paged_kv_indices = safe_to(source.paged_kv_indices, device);
  out.paged_kv_last_page_len = safe_to(source.paged_kv_last_page_len, device);
  out.kv_cache_tokens_nums = safe_to(source.kv_cache_tokens_nums, device);
  out.history_compressed_kv = safe_to(source.history_compressed_kv, device);
  out.history_k_rope = safe_to(source.history_k_rope, device);
  out.ring_cur_seqlen = safe_to(source.ring_cur_seqlen, device);
  out.ring_cache_seqlen = safe_to(source.ring_cache_seqlen, device);
  return out;
}
}  // namespace detail

class AttentionDeviceInput final {
 public:
  torch::Tensor kv_seq_lens;
  torch::Tensor q_cu_seq_lens;
  torch::Tensor new_cache_slots;
  torch::Tensor block_tables;
  // Final bank-relative target addresses; logical tables remain for draft KV.
  torch::Tensor shared_full_block_table;
  torch::Tensor shared_full_slot_mapping;
  torch::Tensor paged_kv_indptr;
  torch::Tensor paged_kv_indices;
  torch::Tensor paged_kv_last_page_len;
  torch::Tensor kv_cache_tokens_nums;
  torch::Tensor history_compressed_kv;
  torch::Tensor history_k_rope;
  torch::Tensor ring_cur_seqlen;
  torch::Tensor ring_cache_seqlen;

  AttentionDeviceInput to(const torch::Device& device) const {
    return detail::attention_device_to(*this, device);
  }
};

enum class TransferType : uint8_t {
  G2H = 0,  // global memory(KVCache store) to host memory(DRAM)
  H2D = 1,  // host memory(DRAM) to device memory(HBM)
  D2G = 2,  // device memory(HBM) to global memory(KVCache store)
  G2D = 3,  // global memory(KVCache store) to device memory(HBM)
  D2H = 4,  // device memory to host memory
  H2G = 5,  // host memory to global store
};

namespace proto {
class StorePrefix;
}

class BlockTransferInfo final {
 public:
  int32_t src_block_id = -1;
  int32_t dst_block_id = -1;
  uint8_t hash_key[XXH3_128BITS_HASH_VALUE_LEN] = {};
  BlockType block_type = BlockType::KV;
  // H2G/G2H only. One prefix is shared by every page of a transfer.
  uint32_t store_page = 0;
  std::shared_ptr<const proto::StorePrefix> store_prefix;
  // The two-argument constructor is also used for local swap metadata where
  // no transport direction exists. Keep that state explicitly invalid so a
  // transport codec cannot read an uninitialized enum value.
  TransferType transfer_type = static_cast<TransferType>(UINT8_MAX);

  BlockTransferInfo(int32_t src_block_id, int32_t dst_block_id) {
    this->src_block_id = src_block_id;
    this->dst_block_id = dst_block_id;
  }

  BlockTransferInfo(int32_t src_id,
                    int32_t dst_id,
                    const uint8_t* key,
                    TransferType type,
                    BlockType btype = BlockType::KV)
      : src_block_id(src_id),
        dst_block_id(dst_id),
        block_type(btype),
        transfer_type(type) {
    memcpy(hash_key, key, XXH3_128BITS_HASH_VALUE_LEN);
  }

  BlockTransferInfo(const BlockTransferInfo& other)
      : src_block_id(other.src_block_id),
        dst_block_id(other.dst_block_id),
        block_type(other.block_type),
        store_page(other.store_page),
        store_prefix(other.store_prefix),
        transfer_type(other.transfer_type) {
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);
  }

  BlockTransferInfo(BlockTransferInfo&& other)
      : src_block_id(other.src_block_id),
        dst_block_id(other.dst_block_id),
        block_type(other.block_type),
        store_page(other.store_page),
        store_prefix(std::move(other.store_prefix)),
        transfer_type(other.transfer_type) {
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);

    other.src_block_id = -1;
    other.dst_block_id = -1;
  }

  BlockTransferInfo& operator=(const BlockTransferInfo& other) {
    src_block_id = other.src_block_id;
    dst_block_id = other.dst_block_id;
    block_type = other.block_type;
    store_page = other.store_page;
    store_prefix = other.store_prefix;
    transfer_type = other.transfer_type;
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);
    return *this;
  }

  BlockTransferInfo& operator=(BlockTransferInfo&& other) {
    src_block_id = other.src_block_id;
    dst_block_id = other.dst_block_id;
    block_type = other.block_type;
    store_page = other.store_page;
    store_prefix = std::move(other.store_prefix);
    transfer_type = other.transfer_type;
    memcpy(hash_key, other.hash_key, XXH3_128BITS_HASH_VALUE_LEN);

    other.src_block_id = -1;
    other.dst_block_id = -1;
    return *this;
  }
};

struct SwaReplayInput {
  // Per-request [start, end) in the shared prefix to rebuild encoder SWA.
  // A start of -1 means the request uses its regular attention history.
  std::vector<int32_t> encoder_starts;
  std::vector<int32_t> encoder_ends;
  // Right-aligned tokens immediately before each query, with -1 padding.
  std::vector<int32_t> engram_history;
  // First position in each prompt's decoder tail, including cold prefill.
  // A negative entry denotes a decode request in a mixed batch.
  std::vector<int32_t> decoder_starts;
};

struct HostWritebackBlock {
  int32_t device_block;
  int32_t host_block;
  BlockType type;
};

class BatchInputMeta {
 public:
  BatchForwardType batch_forward_type;
  int32_t num_sequences = 0;
  int32_t actual_num_sequences = 0;
  int32_t q_max_seq_len = 0;
  int32_t kv_max_seq_len = 0;
  int32_t num_speculative_tokens = 0;
  std::optional<std::vector<uint8_t>> is_prefilling_;
  SwaReplayInput swa_replay;
  uint64_t batch_id = 0;
  bool requires_host_restore = false;
  std::vector<HostWritebackBlock> host_writeback;
  bool is_graph_warmup = false;
};

class EmbeddingInput final {
 public:
  // input embedding
  mutable torch::Tensor input_embedding;

  // embedding ids of each sequence
  std::vector<int32_t> embedding_ids;

  // linear state ids of each sequence
  std::vector<int32_t> linear_state_ids;

  // IntTensor: [n_seq]
  torch::Tensor linear_state_indices;

  std::vector<int32_t> linear_state_read_ids;
  torch::Tensor linear_state_read_indices;

  // Shared static storage only: [state id, Linear group slots...] for each
  // recurrent state this batch reads or writes.
  std::vector<int32_t> linear_state_slot_rows;

  // Shared slab storage: [logical Full block id, physical row per Full layer].
  std::vector<int32_t> full_block_slot_rows;

  // One allocation epoch per Full mapping row, including retained prefixes.
  std::vector<uint64_t> full_block_lease_epochs;

  // request ids of each sequence, used by suffix decoding request identity
  std::vector<std::string> request_ids;

  // chunked prefill case of speculative decoding
  // extra token ids for each sequence, and -1 for last chunk
  std::vector<int32_t> extra_token_ids;

  // Pending PD handoff bootstrap rows for the first MTP decode step.
  std::vector<int32_t> mtp_bootstrap_row_idxes;
  torch::Tensor mtp_bootstrap_embeddings;

  EmbeddingInput to(const torch::Device& device) const {
    EmbeddingInput out;
    out.input_embedding = safe_to(input_embedding, device);
    out.embedding_ids = embedding_ids;
    out.linear_state_ids = linear_state_ids;
    out.linear_state_indices = safe_to(linear_state_indices, device, true);
    out.linear_state_read_ids = linear_state_read_ids;
    out.linear_state_read_indices =
        safe_to(linear_state_read_indices, device, true);
    out.linear_state_slot_rows = linear_state_slot_rows;
    out.full_block_slot_rows = full_block_slot_rows;
    out.full_block_lease_epochs = full_block_lease_epochs;
    out.request_ids = request_ids;
    out.extra_token_ids = extra_token_ids;
    out.mtp_bootstrap_row_idxes = mtp_bootstrap_row_idxes;
    out.mtp_bootstrap_embeddings =
        safe_to(mtp_bootstrap_embeddings, device, true);
    return out;
  }
};

class VlmVisionInput final {
 public:
  // multimodal
  mutable MMBatchData mm_data;

  // deep_stack for Qwen3-VL
  mutable std::vector<torch::Tensor> deep_stacks;

  VlmVisionInput to(const torch::Device& device) const {
    VlmVisionInput out;
    out.mm_data = MMBatchData::to(mm_data, device);
    out.deep_stacks = deep_stacks;
    return out;
  }
};

class ParallelInput final {
 public:
  // num tokens of all workers, mainly used for dp case
  std::vector<int32_t> dp_global_token_nums;
  // Logical sequence counts before speculative/MTP rows are expanded. This
  // remains stable when one request contributes a repair row and token counts
  // are scaled for graph/collective execution.
  std::vector<int32_t> dp_global_sequence_nums;
  // Original DP token counts before empty ranks are padded to one fake token.
  // Attention/FFN paths may need the padded counts, while lm_head output
  // compaction must skip true empty DP ranks.
  std::vector<int32_t> raw_dp_global_token_nums;
  // Real decoder replay rows per DP rank, including zero rows on idle ranks.
  std::vector<int32_t> decoder_replay_dp_token_counts;
  // max kv seq len of all dp shards. Graph key generation uses this so empty
  // DP decode ranks pick the same graph as ranks with real decode tokens.
  std::vector<int32_t> dp_global_kv_max_seq_lens;
  std::vector<int32_t> dp_is_decode;
  // Monotonic per-DP-rank batch identity generations. Increments whenever a
  // DP rank's scheduled (embedding_ids, request_ids) changes across steps so
  // every DP rank can decide symmetrically whether cross-step speculative
  // prelaunch state matches across all DP ranks.
  std::vector<uint64_t> dp_global_batch_generations;
  // Per-DP-rank flag (0 or 1) indicating whether any request on that DP rank
  // has active json_object constrained decoding state in this step.
  std::vector<int32_t> dp_global_json_object_active;
  // Minimum remaining token headroom in already-allocated flat KV blocks on
  // each DP rank (INT32_MAX on empty ranks, 0 when flat KV headroom is
  // unavailable such as mRoPE or grouped caches). Allows all DP ranks to agree
  // symmetrically on block-boundary safety for speculative draft prelaunch.
  std::vector<int32_t> dp_global_kv_block_headroom;
  // Persistent int8 mask for real MegaMoE rows in a captured graph bucket.
  torch::Tensor mega_active_mask;

  DpEpPaddingData dp_ep_padding_data;

#if defined(USE_MLU)
  std::shared_ptr<MLULayerSynchronizerImpl> layer_synchronizer = nullptr;
#elif defined(USE_DCU)
  std::shared_ptr<DCULayerSynchronizerImpl> layer_synchronizer = nullptr;
#elif defined(USE_NPU)
  std::shared_ptr<NPULayerEventRecorder> layer_synchronizer = nullptr;
#endif
  uint32_t layers_per_event = std::numeric_limits<uint32_t>::max();
  std::shared_ptr<LayerSynchronizer> layer_wise_load_synchronizer = nullptr;

  bool synchronize_layer(uint32_t layer_idx) const {
    if (layer_wise_load_synchronizer == nullptr) {
      return true;
    }
    return layer_idx % layers_per_event != 0 ||
           layer_wise_load_synchronizer->synchronize_layer(layer_idx /
                                                           layers_per_event);
  }

  ParallelInput to(const torch::Device& device) const {
    ParallelInput out;
    out.dp_global_token_nums = dp_global_token_nums;
    out.dp_global_sequence_nums = dp_global_sequence_nums;
    out.raw_dp_global_token_nums = raw_dp_global_token_nums;
    out.decoder_replay_dp_token_counts = decoder_replay_dp_token_counts;
    out.dp_global_kv_max_seq_lens = dp_global_kv_max_seq_lens;
    out.dp_is_decode = dp_is_decode;
    out.dp_global_batch_generations = dp_global_batch_generations;
    out.dp_global_json_object_active = dp_global_json_object_active;
    out.dp_global_kv_block_headroom = dp_global_kv_block_headroom;
    out.mega_active_mask = mega_active_mask;
    out.dp_ep_padding_data = dp_ep_padding_data;
#if defined(USE_NPU) || defined(USE_MLU) || defined(USE_DCU)
    out.layer_synchronizer = layer_synchronizer;
#endif
    out.layers_per_event = layers_per_event;
    out.layer_wise_load_synchronizer = layer_wise_load_synchronizer;
    return out;
  }
};

// EPLB mask growth is left to the caller: its factor is not always the
// token-count multiplier.
inline void scale_parallel_token_counts(ParallelInput& parallel,
                                        int32_t multiplier) {
  for (int32_t& token_num : parallel.dp_global_token_nums) {
    token_num *= multiplier;
  }
  for (int32_t& token_num : parallel.raw_dp_global_token_nums) {
    token_num *= multiplier;
  }
}

class ExpertInput final {
 public:
  torch::Tensor expert_load_data;
  torch::Tensor expert_array;
  EplbInfo eplb_info;
  torch::Tensor eplb_decode_token_mask;

  ExpertInput to(const torch::Device& device) const {
    ExpertInput out;
    out.expert_load_data = expert_load_data;
    out.expert_array = expert_array;
    out.eplb_info = eplb_info;
    out.eplb_decode_token_mask =
        safe_to(eplb_decode_token_mask, device, /*non_blocking=*/true);
    return out;
  }
};

class GraphInput final {
 public:
  torch::Tensor attn_mask;
  torch::Tensor tiling_data;
#if defined(USE_NPU)
  torch::Tensor paged_attention_mask;
  std::shared_ptr<npu::AclGraphTaskUpdateContext> acl_graph_task_update_context;
#endif
  torch::Tensor input_tokens_override;

  GraphInput to(const torch::Device& device) const {
    GraphInput out;
    out.attn_mask = safe_to(attn_mask, device, true);
    out.tiling_data = safe_to(tiling_data, device, true);
#if defined(USE_NPU)
    out.paged_attention_mask =
        safe_to(paged_attention_mask, device, /*non_blocking=*/true);
    out.acl_graph_task_update_context = acl_graph_task_update_context;
#endif
    out.input_tokens_override =
        safe_to(input_tokens_override, device, /*non_blocking=*/true);
    return out;
  }
};

}  // namespace xllm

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

// forward_input_builder.h
#pragma once

#include <torch/types.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/batch/batch_input_data.h"
#include "core/framework/batch/sampling_input_builder.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/sequence.h"
#include "core/kv_cache/block/block.h"
#include "core/runtime/forward_params.h"
#include "core/util/slice.h"
#include "core/util/threadpool.h"

namespace xllm {

class CacheTableLayout;
struct ModelArgs;
class SharedKVMappingTracker;

class ForwardInputBuilder final {
 public:
  ForwardInputBuilder(const BatchInputData& data,
                      const ModelArgs* args,
                      ForwardInputOptions options = {},
                      ThreadPool* thread_pool = nullptr,
                      SharedKVMappingTracker* mapping_tracker = nullptr);

  ForwardInput build_forward_input();

 private:
  // Core building methods
  void prepare_cache_tables(const CacheTableLayout* layout);
  void process_sequences_multithreaded();

  // State management
  struct BuilderState {
    // Token and position data
    std::vector<int32_t> flatten_tokens_vec;
    std::vector<int32_t> flatten_positions_vec;
    std::vector<torch::Tensor> mrope_positions_vec;

    SamplingInputBuilder sampling;

    // Sequence-specific grammar state aligned with sampling rows.
    std::vector<JsonObjectGrammarState> json_object_states;
    std::vector<std::string> sample_sequence_ids;
    std::vector<int32_t> sample_prior_output_rows;

    // Sequence metadata
    BatchForwardType batch_forward_type;
    uint32_t max_seq_len = 0;
    uint32_t q_max_seq_len = 0;
    // Tracking token counts in KV cache for linear-attention state setup.
    std::vector<int32_t> kv_cache_tokens_nums;
    std::vector<uint8_t> is_prefilling;
    SwaReplayInput swa_replay;
    std::vector<int32_t> seq_lens;
    std::vector<int32_t> q_cu_seq_lens_{0};

    // Cache and block data
    std::vector<int32_t> new_token_slot_ids;
    std::vector<std::vector<int32_t>> block_tables_vec;
    std::vector<std::vector<int32_t>> shared_full_block_tables;
    std::vector<int32_t> shared_full_slot_mapping;
    std::optional<int32_t> shared_full_read_padding_page;

    // Additional data
    std::vector<int32_t> embedding_ids;
    std::vector<int32_t> linear_state_ids;
    std::vector<int32_t> linear_state_read_ids;
    std::vector<int32_t> linear_state_slot_rows;
    std::vector<int32_t> full_block_slot_rows;
    std::vector<uint64_t> full_block_lease_epochs;
    std::vector<std::string> request_ids;
    std::vector<int32_t> extra_token_ids;
    std::vector<int32_t> eplb_decode_token_mask;
    std::vector<int32_t> mtp_bootstrap_row_idxes;
    std::vector<torch::Tensor> mtp_bootstrap_embeddings;
    std::vector<MMData> scheduled_mm_data_vec;

    // for flashinfer
    std::vector<int32_t> paged_kv_indptr = {0};
    std::vector<int32_t> paged_kv_indices;
    std::vector<int32_t> paged_kv_last_page_len;
  };

  // Helper methods for sequence processing
  void process_single_sequence(int32_t seq_index, BuilderState& state);
  void extract_tokens_and_positions(Sequence* sequence,
                                    uint32_t seq_len,
                                    BuilderState& state);
  void append_linear_state_row(Sequence* sequence, BuilderState& state);

  void handle_sampling_parameters(Sequence* sequence, BuilderState& state);
  void setup_kv_cache_info(int32_t seq_index,
                           uint32_t q_seq_len,
                           BuilderState& state);

  // ForwardInput data
  const std::vector<Sequence*>& sequences_;
  const std::vector<uint32_t>& allowed_max_tokens_;
  const std::vector<torch::Tensor>& input_embeddings_vec_;
  const std::vector<MMData>& mm_data_vec_;
  const ModelArgs* args_;

  // Builder state
  BuilderState state_;
  // Indexed by execution slot, then global sequence row. Workers only write
  // their own rows, including when the first row of a shard is empty.
  std::vector<std::vector<Slice<Block>>> cache_rows_;
  std::vector<torch::Tensor> multi_block_tables_;

  // Configuration
  const bool use_mrope_;
  bool use_multithread_ = false;
  bool build_swa_replay_ = false;
  ForwardInputOptions options_;

  // thread pool for multithreaded processing, not owned
  ThreadPool* thread_pool_ = nullptr;
  uint64_t batch_id_;
  // Owned by the ordered engine input factory, outlives this builder.
  SharedKVMappingTracker* shared_kv_mapping_tracker_ = nullptr;
};

}  // namespace xllm

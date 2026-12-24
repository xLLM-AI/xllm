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
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/model/model_params.h"
#include "core/framework/model/seq_lens.h"
#include "core/layers/common/attention_metadata.h"
#include "core/util/tensor_helper.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/parallel_state/process_group.h"

namespace xllm::layer::v4_cp {

// Per-forward prefill context-parallel plan for DeepSeek-V4.
//
// Cache slot mappings derive from global KV lengths. Keep that axis global
// while localizing query rows, with one metadata row per sequence and 3D
// hidden states.
class DeepseekV4CpContext final {
 public:
  DeepseekV4CpContext(ProcessGroup* group, ModelParams& params);
  DeepseekV4CpContext(const DeepseekV4CpContext&) = delete;
  DeepseekV4CpContext& operator=(const DeepseekV4CpContext&) = delete;

  ~DeepseekV4CpContext() {
    if (dsa_) {
      dsa_->v4_cp_context = nullptr;
    }
  }

  // Row count per rank; segments may differ in length, so the gather is uneven.
  std::vector<int32_t> tokens_per_rank_;
  // Compression and index writes still address global rows.
  torch::Tensor global_q_cu_seq_lens_;

  // KV uses the global RoPE table for the layer's compression ratio.
  std::unordered_map<int32_t, std::pair<torch::Tensor, torch::Tensor>>
      global_rope_by_ratio_;

  // Returns the global RoPE pair for `ratio`, falling back to ratio 1.
  std::pair<torch::Tensor, torch::Tensor> global_rope(int32_t ratio) const {
    auto it = global_rope_by_ratio_.find(ratio);
    if (it == global_rope_by_ratio_.end()) {
      it = global_rope_by_ratio_.find(/*ratio=*/1);
    }
    if (it == global_rope_by_ratio_.end()) {
      return {torch::Tensor(), torch::Tensor()};
    }
    return it->second;
  }

  // Select this rank's rows from a global-ordered tensor (dim 0).
  torch::Tensor shard_rows(const torch::Tensor& global_tensor) const {
    if (!global_tensor.defined()) {
      return global_tensor;
    }
    return global_tensor.index_select(/*dim=*/0, shard_token_indices_);
  }

  // AllGather local rows across the CP group, then restore global order. Two
  // [rows, cols] tensors sharing row semantics ride one collective via a
  // dim-1 cat; a nullopt sharded_aux_hidden_states restores
  // sharded_last_hidden_states alone.
  std::pair<torch::Tensor, std::optional<torch::Tensor>> gather_restore(
      const torch::Tensor& sharded_last_hidden_states,
      const std::optional<torch::Tensor>& sharded_aux_hidden_states =
          std::nullopt) const {
    if (!sharded_aux_hidden_states.has_value()) {
      torch::Tensor gathered = xllm::parallel_state::gather(
          sharded_last_hidden_states.contiguous(), cp_group_, tokens_per_rank_);
      return {gathered.index_select(/*dim=*/0, restore_indices_), std::nullopt};
    }
    const torch::Tensor& aux_hidden_states = sharded_aux_hidden_states.value();
    const int64_t cols = sharded_last_hidden_states.size(1);
    torch::Tensor gathered = xllm::parallel_state::gather(
        torch::cat({sharded_last_hidden_states, aux_hidden_states}, /*dim=*/1),
        cp_group_,
        tokens_per_rank_);
    // Row order restored to global; the two cat halves are still joined on
    // dim 1, so narrow splits them back apart.
    const torch::Tensor gathered_hidden_states =
        gathered.index_select(/*dim=*/0, restore_indices_);
    return {gathered_hidden_states.narrow(1, 0, cols),
            gathered_hidden_states.narrow(1, cols, aux_hidden_states.size(1))};
  }

 private:
  torch::Tensor shard_token_indices_;
  torch::Tensor restore_indices_;
  ProcessGroup* cp_group_ = nullptr;
  DSAMetadata* dsa_ = nullptr;
};

// Splits each sequence into cp_size contiguous segments and keeps segment
// cp_rank. Contiguous (rather than zigzag) keeps every sequence at one
// metadata row, which is what V4's c1/c4/c128/qli metadata expects. The cost is
// causal load imbalance: rank 0 gets short prefixes, the last rank long ones.
//
// Short sequences yield empty segments on the higher ranks. That is legal and
// must stay working -- chunked prefill routinely schedules chunks smaller than
// cp_size.
inline std::vector<std::vector<int64_t>> compute_cp_rows_by_rank(
    int32_t cp_size,
    const std::vector<int32_t>& global_q_seq_lens) {
  CHECK_GT(cp_size, 0);
  std::vector<std::vector<int64_t>> rows_by_rank(cp_size);
  int64_t seq_base = 0;
  for (const int32_t q_i : global_q_seq_lens) {
    const int32_t seg = (q_i + cp_size - 1) / cp_size;
    for (int32_t r = 0; r < cp_size; ++r) {
      const int32_t start = std::min(r * seg, q_i);
      const int32_t end = std::min(start + seg, q_i);
      for (int32_t j = start; j < end; ++j) {
        rows_by_rank[r].push_back(seq_base + j);
      }
    }
    seq_base += q_i;
  }
  return rows_by_rank;
}

// local_kv[i] is a GLOBAL position count, not a row count: cached prefix +
// one past this rank's last row in sequence i. That is what makes the kernel's
// end-of-window query alignment land on this rank's true global positions.
inline void compute_cp_local_seq_lens(
    int32_t cp_size,
    int32_t cp_rank,
    const std::vector<int32_t>& global_q_seq_lens,
    const std::vector<int32_t>& global_kv_seq_lens,
    std::vector<int32_t>* local_q_seq_lens,
    std::vector<int32_t>* local_kv_seq_lens) {
  CHECK_GT(cp_size, 0);
  local_q_seq_lens->clear();
  local_kv_seq_lens->clear();
  local_q_seq_lens->reserve(global_q_seq_lens.size());
  local_kv_seq_lens->reserve(global_q_seq_lens.size());
  for (size_t i = 0; i < global_q_seq_lens.size(); ++i) {
    const int32_t q_i = global_q_seq_lens[i];
    const int32_t seg = (q_i + cp_size - 1) / cp_size;
    const int32_t start = std::min(cp_rank * seg, q_i);
    const int32_t end = std::min(start + seg, q_i);
    local_q_seq_lens->push_back(end - start);
    // prefix = global_kv - global_q is the cached context in front of this
    // forward's query rows; end is one past this rank's last row within them.
    const int32_t prefix = global_kv_seq_lens[i] - q_i;
    local_kv_seq_lens->push_back(prefix + end);
  }
}

inline DeepseekV4CpContext::DeepseekV4CpContext(ProcessGroup* group,
                                                ModelParams& params) {
  if (!group || !params.meta.batch_forward_type.no_decode()) {
    return;
  }
  cp_group_ = group;
  const int32_t cp_size = group->world_size();
  const int32_t cp_rank = group->rank();
  auto& host = params.attention.host;
  CHECK_EQ(host.q_cu_seq_lens.size(), host.kv_seq_lens.size() + 1);
  const auto global_q_seq_lens = util::make_q_seq_lens(host.q_cu_seq_lens);
  const auto global_token_count = host.q_cu_seq_lens.back();
  auto& dsa = *params.attn_metadata->dsa_metadata;
  global_q_cu_seq_lens_ = dsa.actual_seq_lengths_query;

  const std::vector<std::vector<int64_t>> rows_by_rank =
      compute_cp_rows_by_rank(cp_size, global_q_seq_lens);

  std::vector<int32_t> local_q, local_kv;
  compute_cp_local_seq_lens(cp_size,
                            cp_rank,
                            global_q_seq_lens,
                            host.kv_seq_lens,
                            &local_q,
                            &local_kv);

  // gather() concatenates rank-major, so walk ranks in order to learn where
  // each global row lands, then invert: index_select needs
  // restore[global_row] = gathered_position.
  std::vector<int64_t> restore(static_cast<size_t>(global_token_count), 0);
  tokens_per_rank_.reserve(cp_size);
  int64_t gathered_pos = 0;
  for (int32_t r = 0; r < cp_size; ++r) {
    tokens_per_rank_.push_back(static_cast<int32_t>(rows_by_rank[r].size()));
    for (const int64_t global_row : rows_by_rank[r]) {
      restore[static_cast<size_t>(global_row)] = gathered_pos++;
    }
  }
  CHECK_EQ(gathered_pos, global_token_count)
      << "V4 CP segments must cover every global row exactly once";

  const auto device = dsa.actual_seq_lengths_query.device();
  shard_token_indices_ = async_h2d_tensor(rows_by_rank[cp_rank], device);
  restore_indices_ = async_h2d_tensor(restore, device);
  dsa.input_positions = shard_rows(dsa.input_positions);

  // Only attention reads the local extent. Compressor and index writes
  // still use the global start_pos and query offsets.
  util::fill_query_start_loc(host.q_cu_seq_lens, local_q);
  dsa.q_seq_lens = async_h2d_tensor(local_q, device);
  dsa.actual_seq_lengths_query = async_h2d_tensor(host.q_cu_seq_lens, device);
  params.attention.device.q_cu_seq_lens = dsa.actual_seq_lengths_query;
  params.meta.q_max_seq_len = util::max_len(local_q);
  dsa.max_query_len = params.meta.q_max_seq_len;

  host.kv_seq_lens = std::move(local_kv);
  dsa.actual_seq_lengths_kv = async_h2d_tensor(host.kv_seq_lens, device);
  dsa.seq_lens = dsa.actual_seq_lengths_kv;
  params.attention.device.kv_seq_lens = dsa.seq_lens;
  dsa.kv_cu_seq_lens =
      async_h2d_tensor(util::query_start_loc(host.kv_seq_lens), device);
  params.meta.kv_max_seq_len = util::max_len(host.kv_seq_lens);
  dsa.max_seq_len = params.meta.kv_max_seq_len;
  dsa_ = &dsa;
  dsa.v4_cp_context = this;
}

}  // namespace xllm::layer::v4_cp

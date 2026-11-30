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

#include "core/framework/speculative/embedding_cache.h"

#include <glog/logging.h>

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/util/tensor_helper.h"

namespace xllm {

EmbeddingCache::EmbeddingCache(int32_t total_nums, Retention retention)
    : retention_(retention) {
  CHECK_GT(total_nums, 0) << "No embeddings to allocate";
  decode_tails_.resize(total_nums);
}

void EmbeddingCache::write_prefill_target_context(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    const torch::Tensor& next_tokens,
    const torch::Tensor& embeddings,
    const torch::Tensor& logits_indices,
    const torch::Tensor& target_positions) {
  CHECK(next_tokens.defined()) << "prefill target tokens are undefined";
  CHECK(embeddings.defined()) << "prefill target embeddings are undefined";
  CHECK_EQ(next_tokens.dim(), 1) << "prefill target tokens should be [batch]";
  CHECK_EQ(embeddings.dim(), 2)
      << "prefill target embeddings should be [batch, hidden]";
  CHECK_EQ(next_tokens.size(0), static_cast<int64_t>(ids.size()))
      << "prefill target token count mismatch";
  CHECK(request_ids.empty() || request_ids.size() == ids.size())
      << "prefill target request id count mismatch";
  CHECK_EQ(embeddings.size(0), static_cast<int64_t>(ids.size()))
      << "prefill target embedding count mismatch";
  const bool retain_replay_span = retention_ == Retention::REPLAY;
  torch::Tensor selected_positions;
  if (retain_replay_span && target_positions.defined() &&
      target_positions.dim() == 2) {
    CHECK_EQ(target_positions.size(0), 3);
    selected_positions = target_positions;
    if (selected_positions.size(1) != static_cast<int64_t>(ids.size())) {
      CHECK(logits_indices.defined());
      torch::Tensor position_idxes = logits_indices.to(
          torch::dtype(torch::kLong).device(selected_positions.device()));
      selected_positions =
          selected_positions.index_select(/*dim=*/1, position_idxes);
    }
    CHECK_EQ(selected_positions.size(1), static_cast<int64_t>(ids.size()));
    selected_positions = selected_positions.to(
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
  }

  const torch::Tensor next_tokens_cpu =
      to_cpu_contiguous(next_tokens, torch::kInt64);
  const int64_t* next_tokens_data = next_tokens_cpu.const_data_ptr<int64_t>();
  const int32_t num_ids = static_cast<int32_t>(ids.size());
  for (int32_t i = 0; i < num_ids; ++i) {
    const int64_t token = next_tokens_data[i];
    CHECK_GE(token, 0) << "prefill target token should be valid";
    CHECK_LE(token, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
        << "prefill target token overflow";

    DecodeTail tail;
    auto& [request_id, state] = tail;
    if (!request_ids.empty()) {
      request_id = request_ids[i];
    }
    state.valid = true;
    state.token_id = static_cast<int32_t>(token);
    if (retention_ != Retention::TOKENS_ONLY) {
      state.embedding =
          clone_contiguous_detached_tensor(embeddings.select(/*dim=*/0, i));
    }
    if (retain_replay_span) {
      // The prefill tail is a single emitted position; seed the replay span
      // from the already-detached clone so later producer reuse cannot alias.
      state.replay_token_ids = {state.token_id};
      state.replay_embeddings = state.embedding.unsqueeze(0);
      if (selected_positions.defined()) {
        state.replay_mrope_positions = clone_contiguous_detached_tensor(
            selected_positions.select(1, i).unsqueeze(1));
      }
    }

    decode_tails_[embedding_slot_index(ids[i])] = std::move(tail);
  }
}

void EmbeddingCache::write_mtp_bootstrap_context(
    int32_t embedding_id,
    const std::string& request_id,
    int32_t token_id,
    const torch::Tensor& embedding,
    const torch::Tensor& target_position) {
  CHECK(embedding.defined()) << "MTP bootstrap embedding is undefined";
  CHECK_GE(token_id, 0) << "MTP bootstrap token should be valid";
  auto& tail = decode_tails_[embedding_slot_index(embedding_id)];
  const auto& [cached_request_id, cached_state] = tail;
  if (cached_state.valid && !request_id.empty() &&
      cached_request_id == request_id) {
    return;
  }
  DecodeState state;
  state.valid = true;
  state.token_id = token_id;
  state.embedding = clone_contiguous_detached_tensor(embedding);
  if (retention_ == Retention::REPLAY) {
    state.replay_token_ids = {state.token_id};
    state.replay_embeddings = state.embedding.unsqueeze(0);
    if (target_position.defined() && target_position.dim() == 1 &&
        target_position.numel() == 3) {
      state.replay_mrope_positions =
          clone_contiguous_detached_tensor(target_position
                                               .to(torch::TensorOptions()
                                                       .dtype(torch::kInt32)
                                                       .device(torch::kCPU))
                                               .reshape({3, 1}));
    }
  }
  tail = {request_id, std::move(state)};
}

void EmbeddingCache::write_target_context(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& target_hidden_states,
    std::span<const size_t> failed_sequence_indices) {
  const size_t num_ids = ids.size();
  if (failed_sequence_indices.size() == num_ids) {
    for (const int32_t id : ids) {
      decode_tails_[embedding_slot_index(id)] = DecodeTail{};
    }
    return;
  }
  CHECK_EQ(accepted_tokens.dim(), 2)
      << "accepted target tokens should be [batch, width]";
  CHECK_EQ(target_hidden_states.dim(), 3)
      << "target embeddings must be [batch, width, hidden]";
  CHECK_EQ(accepted_tokens.size(0), static_cast<int64_t>(ids.size()))
      << "accepted token batch mismatch";
  const bool has_request_ids = !request_ids.empty();
  CHECK(!has_request_ids || request_ids.size() == ids.size())
      << "accepted request id count mismatch";
  CHECK_EQ(target_hidden_states.size(/*dim=*/0),
           static_cast<int64_t>(ids.size()))
      << "accepted embedding batch mismatch";
  CHECK_EQ(accepted_tokens.size(/*dim=*/1),
           target_hidden_states.size(/*dim=*/1))
      << "accepted token/embedding width mismatch";

  const torch::Tensor accepted_tokens_cpu =
      to_cpu_contiguous(accepted_tokens, torch::kInt64);
  const int64_t* accepted_tokens_data =
      accepted_tokens_cpu.const_data_ptr<int64_t>();
  const int32_t token_width = static_cast<int32_t>(accepted_tokens.size(1));
  const bool retain_replay_span = retention_ == Retention::REPLAY;
  const auto failed_end = failed_sequence_indices.end();
  auto next_failed = failed_sequence_indices.begin();
  for (size_t i = 0; i < num_ids; ++i) {
    auto& tail = decode_tails_[embedding_slot_index(ids[i])];
    if (next_failed != failed_end && *next_failed == i) {
      tail = DecodeTail{};
      ++next_failed;
      continue;
    }
    const int64_t* request_token_ids =
        accepted_tokens_data + static_cast<int64_t>(i) * token_width;
    int32_t accepted_len = 0;
    for (; accepted_len < token_width; ++accepted_len) {
      const int64_t token = request_token_ids[accepted_len];
      if (token < 0) {
        break;
      }
      CHECK_LE(token, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
          << "accepted token overflow";
    }
    CHECK_GT(accepted_len, 0)
        << "each sequence must have at least one accepted target token";

    const int32_t last_idx = accepted_len - 1;
    DecodeTail updated;
    auto& [request_id, state] = updated;
    if (has_request_ids) {
      request_id = request_ids[i];
    }
    state.valid = true;
    state.all_draft_accepted = accepted_len == token_width;
    state.token_id = static_cast<int32_t>(request_token_ids[last_idx]);
    state.position_offset = last_idx;
    if (retention_ == Retention::TOKENS_ONLY) {
      tail = std::move(updated);
      continue;
    }
    const auto row = target_hidden_states.select(/*dim=*/0, i);
    if (retain_replay_span) {
      state.replay_token_ids.assign(request_token_ids,
                                    request_token_ids + accepted_len);
      state.replay_embeddings = clone_contiguous_detached_tensor(
          row.narrow(/*dim=*/0, /*start=*/0, accepted_len));
      state.embedding = state.replay_embeddings.select(/*dim=*/0, last_idx);
    } else if (last_idx > 0) {
      state.prev_token_id =
          static_cast<int32_t>(request_token_ids[last_idx - 1]);
      const auto pair = clone_contiguous_detached_tensor(
          row.narrow(/*dim=*/0, /*start=*/last_idx - 1, /*length=*/2));
      state.prev_embedding = pair.select(/*dim=*/0, /*index=*/0);
      state.embedding = pair.select(/*dim=*/0, /*index=*/1);
    } else {
      state.embedding =
          clone_contiguous_detached_tensor(row.select(/*dim=*/0, last_idx));
    }

    tail = std::move(updated);
  }
}

std::vector<EmbeddingCache::DecodeState> EmbeddingCache::read_decode_states(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids) const {
  CHECK(!ids.empty()) << "decode ids should not be empty";
  const size_t num_ids = ids.size();
  const bool has_request_ids = !request_ids.empty();
  CHECK(!has_request_ids || request_ids.size() == num_ids)
      << "decode request id count mismatch";
  std::vector<DecodeState> states;
  states.reserve(num_ids);
  for (size_t i = 0; i < num_ids; ++i) {
    const auto& [request_id, state] =
        decode_tails_[embedding_slot_index(ids[i])];
    if (state.valid && (!has_request_ids || request_id == request_ids[i])) {
      states.push_back(state);
    } else {
      states.emplace_back().token_id = 0;
    }
  }
  return states;
}

std::vector<int32_t> EmbeddingCache::read_accepted_prefix_lengths(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids) const {
  const size_t num_ids = ids.size();
  CHECK_GT(num_ids, 0) << "decode ids should not be empty";
  const bool has_request_ids = !request_ids.empty();
  CHECK(!has_request_ids || request_ids.size() == num_ids)
      << "embedding_id / request_id count mismatch";
  std::vector<int32_t> accepted_prefix_lengths;
  accepted_prefix_lengths.reserve(num_ids);
  for (size_t i = 0; i < num_ids; ++i) {
    const auto& [request_id, state] =
        decode_tails_[embedding_slot_index(ids[i])];
    const bool valid =
        state.valid && (!has_request_ids || request_id == request_ids[i]);
    accepted_prefix_lengths.push_back(valid ? state.position_offset + 1 : 1);
  }
  return accepted_prefix_lengths;
}

size_t EmbeddingCache::embedding_slot_index(int32_t embedding_id) const {
  const size_t index = static_cast<size_t>(embedding_id);
  CHECK_LT(index, decode_tails_.size())
      << "invalid embedding slot " << embedding_id;
  return index;
}

}  // namespace xllm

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

#include "core/common/constants.h"
#include "core/util/tensor_helper.h"

namespace xllm {

EmbeddingCache::EmbeddingCache(int32_t total_nums) {
  CHECK_GT(total_nums, 0) << "No embeddings to allocate";
  decode_tails_.resize(total_nums);
}

void EmbeddingCache::write_prefill_target_context(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    Slice<int64_t> next_tokens,
    const torch::Tensor& target_hidden_states,
    const torch::Tensor& mrope_positions) {
  flush_pending_context();
  const size_t num_ids = ids.size();
  for (size_t i = 0; i < num_ids; ++i) {
    if (ids[i] == kPadSlotId && request_ids[i].empty()) {
      continue;
    }
    const int64_t token = next_tokens[i];
    CHECK_GE(token, 0) << "prefill target token should be valid";
    CHECK_LE(token, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
        << "prefill target token overflow";

    DecodeTail tail;
    auto& [request_id, state] = tail;
    request_id = request_ids[i];
    state.token_id = static_cast<int32_t>(token);
    if (target_hidden_states.defined()) {
      state.accepted_token_ids_ = {state.token_id};
      state.accepted_embeddings_ = clone_contiguous_detached_tensor(
          target_hidden_states.narrow(/*dim=*/0, i, /*length=*/1));
    }

    if (mrope_positions.defined()) {
      state.prefill_mrope_position_ = clone_contiguous_detached_tensor(
          mrope_positions.select(/*dim=*/1, i));
    }
    decode_tails_[embedding_slot_index(ids[i])] = std::move(tail);
  }
}

void EmbeddingCache::write_mtp_bootstrap_context(
    int32_t embedding_id,
    const std::string& request_id,
    int32_t token_id,
    const torch::Tensor& embedding,
    const torch::Tensor& mrope_position) {
  flush_pending_context();
  auto& tail = decode_tails_[embedding_slot_index(embedding_id)];
  if (!request_id.empty() && tail.first == request_id) {
    return;
  }
  CHECK_GE(token_id, 0) << "MTP bootstrap token should be valid";
  DecodeState state;
  state.token_id = token_id;
  state.accepted_token_ids_ = {state.token_id};
  state.accepted_embeddings_ =
      clone_contiguous_detached_tensor(embedding.unsqueeze(/*dim=*/0));
  if (mrope_position.defined()) {
    state.prefill_mrope_position_ =
        clone_contiguous_detached_tensor(mrope_position);
  }
  tail = {request_id, std::move(state)};
}

void EmbeddingCache::defer_target_context(std::vector<int32_t> ids,
                                          std::vector<std::string> request_ids,
                                          torch::Tensor device_tokens,
                                          torch::Tensor host_tokens,
                                          StreamEventPtr ready) {
  flush_pending_context();
  pending_.emplace(std::move(ids),
                   std::move(request_ids),
                   std::move(device_tokens),
                   std::move(host_tokens),
                   std::move(ready));
}

torch::Tensor EmbeddingCache::pending_tokens(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids) const {
  if (!pending_ || pending_->embedding_ids != ids ||
      pending_->request_ids != request_ids) {
    return {};
  }
  return pending_->device_tokens;
}

void EmbeddingCache::flush_pending_context() {
  if (!pending_) {
    return;
  }
  CHECK(!pending_->ready || pending_->ready->synchronize());
  store_target_context(pending_->embedding_ids,
                       pending_->request_ids,
                       pending_->host_tokens,
                       {},
                       {});
  pending_.reset();
}

void EmbeddingCache::write_target_context(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& target_hidden_states,
    std::span<const size_t> failed_sequence_indices) {
  flush_pending_context();
  store_target_context(ids,
                       request_ids,
                       accepted_tokens,
                       target_hidden_states,
                       failed_sequence_indices);
}

void EmbeddingCache::store_target_context(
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
  CHECK_EQ(accepted_tokens.size(/*dim=*/0), static_cast<int64_t>(num_ids))
      << "accepted token batch mismatch";
  if (target_hidden_states.defined()) {
    CHECK(target_hidden_states.sizes().slice(/*N=*/0, /*M=*/2) ==
          accepted_tokens.sizes())
        << "target embeddings must match accepted token rows and width";
  }

  const torch::Tensor accepted_tokens_cpu =
      to_cpu_contiguous(accepted_tokens, torch::kInt64);
  const int64_t* accepted_tokens_data =
      accepted_tokens_cpu.const_data_ptr<int64_t>();
  const int32_t token_width = static_cast<int32_t>(accepted_tokens.size(1));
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
    request_id = request_ids[i];
    state.token_id = static_cast<int32_t>(request_token_ids[last_idx]);
    state.position_offset = last_idx;
    if (target_hidden_states.defined()) {
      const auto row = target_hidden_states.select(/*dim=*/0, i);
      state.accepted_token_ids_.assign(request_token_ids,
                                       request_token_ids + accepted_len);
      state.accepted_embeddings_ = clone_contiguous_detached_tensor(
          row.narrow(/*dim=*/0, /*start=*/0, accepted_len));
    }

    tail = std::move(updated);
  }
}

std::vector<EmbeddingCache::DecodeState> EmbeddingCache::read_decode_states(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids) {
  flush_pending_context();
  const size_t num_ids = ids.size();
  std::vector<DecodeState> states;
  states.reserve(num_ids);
  for (size_t i = 0; i < num_ids; ++i) {
    const auto& [request_id, state] =
        decode_tails_[embedding_slot_index(ids[i])];
    if (request_id == request_ids[i]) {
      states.push_back(state);
    } else {
      states.emplace_back();
    }
  }
  return states;
}

std::vector<int32_t> EmbeddingCache::read_accepted_prefix_lengths(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids) {
  flush_pending_context();
  const size_t num_ids = ids.size();
  std::vector<int32_t> accepted_prefix_lengths;
  accepted_prefix_lengths.reserve(num_ids);
  for (size_t i = 0; i < num_ids; ++i) {
    const auto& [request_id, state] =
        decode_tails_[embedding_slot_index(ids[i])];
    accepted_prefix_lengths.push_back(
        request_id == request_ids[i] ? state.position_offset + 1 : 1);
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

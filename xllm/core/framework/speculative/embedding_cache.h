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
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/macros.h"
#include "core/platform/stream_event.h"
#include "core/util/slice.h"

namespace xllm {

class EmbeddingCache final {
 public:
  struct DecodeState {
    // Last accepted target token and its correction offset relative to the
    // scheduler-provided decode row. All model input builders should derive the
    // current real position from this offset.
    int32_t token_id = -1;
    int32_t position_offset = 0;
    std::vector<int32_t> accepted_token_ids_;
    torch::Tensor accepted_embeddings_;
    torch::Tensor prefill_mrope_position_;
  };

  explicit EmbeddingCache(int32_t total_nums);

  DISALLOW_COPY_AND_ASSIGN(EmbeddingCache);

  void write_prefill_target_context(
      const std::vector<int32_t>& embedding_ids,
      const std::vector<std::string>& request_ids,
      Slice<int64_t> next_tokens,
      const torch::Tensor& target_hidden_states = {},
      const torch::Tensor& mrope_positions = {});

  void write_mtp_bootstrap_context(int32_t embedding_id,
                                   const std::string& request_id,
                                   int32_t token_id,
                                   const torch::Tensor& embedding,
                                   const torch::Tensor& mrope_position);

  // Writes target validate output after rejection sampling. accepted_tokens is
  // a contiguous accepted prefix padded by -1; target_hidden_states keeps the
  // corresponding target hidden states for the next draft extend input.
  void write_target_context(
      const std::vector<int32_t>& embedding_ids,
      const std::vector<std::string>& request_ids,
      const torch::Tensor& accepted_tokens,
      const torch::Tensor& target_hidden_states = {},
      std::span<const size_t> failed_sequence_indices = {});

  // A continuing batch can reuse device tokens while the host copy is in
  // flight. The first host lookup or subsequent write materializes the
  // per-request tails.
  void defer_target_context(std::vector<int32_t> embedding_ids,
                            std::vector<std::string> request_ids,
                            torch::Tensor device_tokens,
                            torch::Tensor host_tokens,
                            StreamEventPtr ready);
  torch::Tensor pending_tokens(
      const std::vector<int32_t>& embedding_ids,
      const std::vector<std::string>& request_ids) const;

  std::vector<DecodeState> read_decode_states(
      const std::vector<int32_t>& embedding_ids,
      const std::vector<std::string>& request_ids);
  std::vector<int32_t> read_accepted_prefix_lengths(
      const std::vector<int32_t>& embedding_ids,
      const std::vector<std::string>& request_ids);

 private:
  struct PendingContext {
    std::vector<int32_t> embedding_ids;
    std::vector<std::string> request_ids;
    torch::Tensor device_tokens;
    torch::Tensor host_tokens;
    StreamEventPtr ready;
  };

  void flush_pending_context();
  void store_target_context(const std::vector<int32_t>& embedding_ids,
                            const std::vector<std::string>& request_ids,
                            const torch::Tensor& accepted_tokens,
                            const torch::Tensor& target_hidden_states,
                            std::span<const size_t> failed_sequence_indices);

  std::optional<PendingContext> pending_;
  using DecodeTail = std::pair<std::string, DecodeState>;
  std::vector<DecodeTail> decode_tails_;

  size_t embedding_slot_index(int32_t embedding_id) const;
};

}  // namespace xllm

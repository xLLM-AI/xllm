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

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/common/macros.h"
#include "core/framework/speculative/eagle_draft_input.h"
#include "core/util/tensor_helper.h"

namespace xllm {

// How a batch's sequences are sampled. MIXED is the only mode that carries a
// do_sample tensor for the per-row choice.
enum class SamplingMode : int8_t { GREEDY, RANDOM, MIXED };

class Token;

struct RequestSamplingParam {
  float frequency_penalty = 0.0;
  float presence_penalty = 0.0;
  float repetition_penalty = 1.0;
  float temperature = 1.0;
  float top_p = 1.0;
  int64_t top_k = 0;
  float min_p = 0.0;
  std::optional<int64_t> seed;
  uint32_t min_tokens = 0;
  // Task execution advances accepted lengths on device, after input staging.
  bool device_min_tokens = false;
  int64_t vocab_size = 0;
  std::unordered_map<int32_t, float> logit_bias;
  std::optional<std::vector<int32_t>> allowed_token_ids;
  std::vector<std::vector<int32_t>> bad_words_token_ids;
  std::vector<int32_t> all_stop_token_ids;
  bool logprobs = false;
  int64_t top_logprobs = 0;
  bool is_embeddings = false;
  bool json_object = false;
};

class SamplingSelection final {
 public:
  // selected tokens are tokens for sampling the next token,
  // including the generated tokens and the last prompt token
  // IntTensor
  PROPERTY(torch::Tensor, logits_indices);

  // [num_seqs] BoolTensor
  PROPERTY(torch::Tensor, do_sample);

  // How this batch's sequences are sampled (see SamplingMode).
  PROPERTY(SamplingMode, sampling_mode) = SamplingMode::GREEDY;
};

class SamplingDistribution final {
 public:
  // [num_tokens] FloatTensor
  PROPERTY(torch::Tensor, temperatures);

  // [num_tokens] FloatTensor
  PROPERTY(torch::Tensor, top_p);

  // Minimum probability relative to the largest probability in each row.
  PROPERTY(torch::Tensor, min_p);

  // [num_tokens] LongTensor
  PROPERTY(torch::Tensor, top_k);
};

class SamplingPenalties final {
 public:
  // [num_tokens] FloatTensor
  PROPERTY(torch::Tensor, frequency_penalties);

  // [num_tokens] FloatTensor
  PROPERTY(torch::Tensor, presence_penalties);

  // [num_tokens] FloatTensor
  PROPERTY(torch::Tensor, repetition_penalties);

  // the unique token id and count of each sequence in the batch.
  // [num_tokens, max_unique_tokens] LongTensor
  PROPERTY(torch::Tensor, unique_token_ids);

  // [num_tokens, max_unique_tokens] IntTensor
  PROPERTY(torch::Tensor, unique_token_counts);

  // the number of unique tokens in each sequence.
  // [num_tokens] IntTensor
  PROPERTY(torch::Tensor, unique_token_ids_lens);
};

class SamplingConstraints final {
 public:
  // Compact allowed-token bitmask [num_tokens, ceil(vocab/32)] int32.
  PROPERTY(torch::Tensor, filter_bitmask);

  // Compact task minimum-length constraints. Limits are absolute logical
  // input positions; remaining counts are refreshed before target sampling.
  PROPERTY(torch::Tensor, min_token_positions);

  PROPERTY(torch::Tensor, min_tokens_remaining);

  // [selected_rows, stop_ids], int64; -1 pads unconstrained entries.
  PROPERTY(torch::Tensor, min_token_ids);

  // Right-aligned tokenized words [rows, words, width] and generated suffixes
  // [rows, width - 1], padded with -1. Prompt tokens never match bad words.
  PROPERTY(torch::Tensor, bad_words);

  PROPERTY(torch::Tensor, bad_word_suffix);
};

class SamplingRandom final {
 public:
  PROPERTY(torch::Tensor, seeds);

  PROPERTY(torch::Tensor, seed_offsets);
};

class SamplingOutput final {
 public:
  // whether to output logprobs for each generated token.
  PROPERTY(bool, logprobs) = false;

  // whether to get the embeddings of the tokens. used by embeddings model.
  PROPERTY(bool, is_embeddings) = false;

  // max number of top logprobs in the batch.
  // only used when logprobs is true.
  PROPERTY(int64_t, max_top_logprobs) = 0;
};

class SamplingParameters final {
 public:
  void init(const std::vector<const RequestSamplingParam*>& req_sampling_params,
            const std::vector<int32_t>& logits_indices,
            std::vector<std::vector<int64_t>> token_ids,
            std::vector<std::vector<int32_t>> token_counts);

  SamplingParameters to(const torch::Device& device,
                        torch::ScalarType dtype) const;

  PROPERTY(SamplingSelection, selection);
  FORWARD_PROPERTY(torch::Tensor, logits_indices, selection);
  FORWARD_PROPERTY(torch::Tensor, do_sample, selection);
  FORWARD_PROPERTY(SamplingMode, sampling_mode, selection);

  PROPERTY(SamplingDistribution, distribution);
  FORWARD_PROPERTY(torch::Tensor, temperatures, distribution);
  FORWARD_PROPERTY(torch::Tensor, top_p, distribution);
  FORWARD_PROPERTY(torch::Tensor, min_p, distribution);
  FORWARD_PROPERTY(torch::Tensor, top_k, distribution);

  PROPERTY(SamplingPenalties, penalties);
  FORWARD_PROPERTY(torch::Tensor, frequency_penalties, penalties);
  FORWARD_PROPERTY(torch::Tensor, presence_penalties, penalties);
  FORWARD_PROPERTY(torch::Tensor, repetition_penalties, penalties);
  FORWARD_PROPERTY(torch::Tensor, unique_token_ids, penalties);
  FORWARD_PROPERTY(torch::Tensor, unique_token_counts, penalties);
  FORWARD_PROPERTY(torch::Tensor, unique_token_ids_lens, penalties);

  PROPERTY(SamplingConstraints, constraints);
  FORWARD_PROPERTY(torch::Tensor, filter_bitmask, constraints);
  FORWARD_PROPERTY(torch::Tensor, min_token_positions, constraints);
  FORWARD_PROPERTY(torch::Tensor, min_tokens_remaining, constraints);
  FORWARD_PROPERTY(torch::Tensor, min_token_ids, constraints);
  FORWARD_PROPERTY(torch::Tensor, bad_words, constraints);
  FORWARD_PROPERTY(torch::Tensor, bad_word_suffix, constraints);

  PROPERTY(torch::Tensor, logits_bias);

  PROPERTY(SamplingRandom, random);
  FORWARD_PROPERTY(torch::Tensor, seeds, random);
  FORWARD_PROPERTY(torch::Tensor, seed_offsets, random);

  PROPERTY(SamplingOutput, output);
  FORWARD_PROPERTY(bool, logprobs, output);
  FORWARD_PROPERTY(bool, is_embeddings, output);
  FORWARD_PROPERTY(int64_t, max_top_logprobs, output);

  // Accepted overlap tokens not yet present in the scheduler's token counts.
  PROPERTY(torch::Tensor, prefix_tokens);

  int64_t num_sample_seqs() const {
    return logits_indices().defined() ? logits_indices().numel() : 0;
  }

  // An all-greedy batch reporting no distribution values only needs the
  // argmax; the argmax-preserving transforms (temperature, min-p, top-k/
  // top-p) are dead on it.
  bool is_all_greedy() const {
    return sampling_mode() == SamplingMode::GREEDY && !logprobs();
  }
};

inline void prepare_draft_sampling(bool is_probabilistic_draft,
                                   SamplingParameters& sampling_params) {
  sampling_params.logprobs() = false;
  sampling_params.max_top_logprobs() = 0;
  sampling_params.constraints() = SamplingConstraints{};
  sampling_params.prefix_tokens() = torch::Tensor();
  sampling_params.random() = SamplingRandom{};
  if (!is_probabilistic_draft) {
    sampling_params.sampling_mode() = SamplingMode::GREEDY;
    sampling_params.do_sample() = torch::Tensor();
    sampling_params.distribution() = SamplingDistribution{};
  }
}

inline void clear_all_sampling_fields(SamplingParameters& sampling_params) {
  sampling_params.logits_indices() = torch::Tensor();
  sampling_params.do_sample() = torch::Tensor();
  sampling_params.distribution() = SamplingDistribution{};
  sampling_params.penalties() = SamplingPenalties{};
  sampling_params.constraints() = SamplingConstraints{};
  sampling_params.logits_bias() = torch::Tensor();
  sampling_params.random() = SamplingRandom{};
  sampling_params.prefix_tokens() = torch::Tensor();
}

// Advance the compact generated suffix with a padded accepted-token prefix.
torch::Tensor append_token_suffix(const torch::Tensor& suffix,
                                  const torch::Tensor& tokens);

// Repair state staged before the previous overlap output was committed.
// Int64 row indices on prior_tokens' device. Asynchronous callers retain their
// own H2D staging until the copy completes.
void advance_sampling_history(SamplingParameters& params,
                              const torch::Tensor& prior_tokens,
                              const torch::Tensor& output_rows);

// Draft proposals and acceptances executed by the verifier, before output
// truncation. Accepted drafts exclude the target replacement/bonus token.
struct SpeculativeTokenStats {
  int64_t num_accepted_draft_tokens_ = 0;
  int64_t proposed_tokens = 0;
  // Actual verifier invocations, including rounds with no selected drafts.
  int64_t verified_rounds = 0;
};

class SampleOutput final {
 public:
  // Host access only: tensors must be CPU-contiguous. next_tokens is int32 or
  // int64 with shape [num_seq] for ordinary sampling, or [num_seq, width] for
  // speculative sampling. Optional float32 logprobs match that shape; paired
  // int64 top_tokens/float32 top_logprobs append a top-k dimension.
  // Returned top-k slices borrow this output's tensor storage; keep it alive
  // and unchanged while using the Token. The overload must match token rank.
  Token token_at(int64_t output_idx) const;
  Token token_at(int64_t output_idx, int64_t token_idx) const;

  void clear_embeddings();

  // [num_seq, ...] LongTensor
  torch::Tensor next_tokens;

  EagleDraftInput eagle_draft_input_;

  // [num_seq, ...] FloatTensor
  torch::Tensor logprobs;

  // [num_seq, ..., top_k] FloatTensor
  torch::Tensor top_logprobs;
  // [num_seq, ..., top_k] LongTensor
  torch::Tensor top_tokens;

  // [num_seq, ..., embed_dim] FloatTensor (full forward hidden on the
  // speculative target-prefill path; see `selected_embeddings`).
  torch::Tensor embeddings;

  // Per-sequence target-prefill hidden: one row per sequence, in
  // `logits_indices` order. Separate from `embeddings` because under CP
  // `embeddings` holds only the local shard, whose rows cannot be re-indexed
  // per-sequence by the all-gather-space `logits_indices`.
  torch::Tensor selected_embeddings;

  std::vector<std::vector<torch::Tensor>> mm_embeddings;
};

}  // namespace xllm

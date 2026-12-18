/* Copyright 2026 The xLLM Authors.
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

#include "core/framework/batch/batch_output_handler.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/util/slice.h"

namespace xllm {
namespace {

Token make_token(const RawToken& raw_token) {
  Token token(raw_token.id);
  if (raw_token.logprob.has_value()) {
    token.logprob = raw_token.logprob.value();
  }
  token.top_tokens = raw_token.top_tokens;
  token.top_logprobs = raw_token.top_logprobs;
  return token;
}

Token make_empty_logprob_placeholder(const Sequence& seq) {
  const auto prompt_tokens = seq.tokens();
  const int64_t placeholder_token_id =
      prompt_tokens.empty() ? 0 : prompt_tokens[0];
  return Token(placeholder_token_id);
}

void update_sequence_embedding(Sequence& seq, const torch::Tensor& embedding) {
  if (seq.cancelled()) {
    return;
  }
  torch::Tensor cur_seq_embed = embedding.to(/*dtype=*/torch::kFloat32);
  seq.update_embeddings(cur_seq_embed);
}

void fail_requests(const std::vector<Sequence*>& sequences,
                   const RawForwardOutput& raw_output) {
  if (raw_output.json_object_errors.empty()) {
    return;
  }

  std::unordered_map<std::string, Sequence*> sequences_by_sample_id;
  sequences_by_sample_id.reserve(sequences.size());
  for (Sequence* sequence : sequences) {
    const bool inserted =
        sequences_by_sample_id.emplace(sequence->sample_sequence_id(), sequence)
            .second;
    CHECK(inserted) << "duplicate sampled sequence id in batch: "
                    << sequence->sample_sequence_id();
  }

  std::unordered_map<std::string, Status> request_errors;
  request_errors.reserve(raw_output.json_object_errors.size());
  for (const auto& error : raw_output.json_object_errors) {
    const auto sequence_iter =
        sequences_by_sample_id.find(error.sample_sequence_id);
    CHECK(sequence_iter != sequences_by_sample_id.end())
        << "json_object output error references unknown sampled sequence id: "
        << error.sample_sequence_id;
    request_errors.try_emplace(
        sequence_iter->second->request_id(),
        Status(/*code=*/StatusCode::UNKNOWN,
               "json_object constrained decoding failed for " +
                   error.sample_sequence_id + ": " + error.message));
  }

  for (Sequence* sequence : sequences) {
    const auto error = request_errors.find(sequence->request_id());
    if (error != request_errors.end() && !sequence->cancelled()) {
      sequence->fail(error->second);
    }
  }
}

}  // namespace

void BatchOutputHandler::prepare(const BatchInputData& data) {
  clear();
  output_targets_.reserve(data.sequences.size());
  for (size_t seq_index = 0; seq_index < data.sequences.size(); ++seq_index) {
    add_sequence_targets(*data.sequences[seq_index],
                         data.allowed_max_tokens[seq_index]);
  }
}

void BatchOutputHandler::add_sequence_targets(Sequence& sequence,
                                              uint32_t token_budget) {
  const uint32_t n_tokens = static_cast<uint32_t>(sequence.tokens().size());
  const uint32_t n_kv_cache_tokens = sequence.kv_state().kv_cache_tokens_num();
  if (n_tokens <= n_kv_cache_tokens) {
    return;
  }

  const uint32_t q_seq_len =
      std::min(n_tokens - n_kv_cache_tokens, token_budget);
  const uint32_t seq_len = q_seq_len + n_kv_cache_tokens;
  const auto& sample_slots = sequence.sample_slots();

  if (sample_slots.empty()) {
    if (seq_len == n_tokens) {
      output_targets_.emplace_back(OutputTarget{sequence});
    }
    return;
  }

  for (const auto& sample_slot : sample_slots) {
    const uint32_t sample_source_position = sample_slot.source_position();
    if (sample_source_position < n_kv_cache_tokens ||
        sample_source_position >= seq_len) {
      continue;
    }
    output_targets_.emplace_back(
        OutputTarget{sequence, /*from_sample_slot=*/true});
  }
}

void BatchOutputHandler::process_sample_output(
    const std::vector<Sequence*>& sequences,
    const RawForwardOutput& raw_output,
    BatchOutputAction action) {
  const bool replace_fake_token = action == BatchOutputAction::COMMIT_PENDING;
  fail_requests(sequences, raw_output);
  const auto& outputs = raw_output.outputs;
  const size_t num_outputs = outputs.size();

  for (size_t output_idx = 0; output_idx < output_targets_.size();
       ++output_idx) {
    const auto& target = output_targets_[output_idx];
    auto* seq = &target.sequence.get();

    if (seq->cancelled() || seq->error_status().has_value()) {
      continue;
    }

    const auto* raw_sample =
        output_idx < outputs.size() ? &outputs[output_idx] : nullptr;
    if (raw_sample != nullptr) {
      seq->record_speculative_token_stats(raw_sample->speculative_token_stats);
      if (!raw_sample->mm_embeddings.empty()) {
        seq->update_mm_embeddings(raw_sample->mm_embeddings,
                                  raw_sample->mm_embeddings_metadata);
      }
    }

    if (!target.from_sample_slot && seq->finished()) {
      continue;
    }

    if (raw_sample == nullptr || raw_sample->tokens.empty()) {
      if (target.from_sample_slot) {
        append_token_for_sequence(
            seq, make_empty_logprob_placeholder(*seq), 0, replace_fake_token);
      }
      continue;
    }

    for (size_t token_idx = 0; token_idx < raw_sample->tokens.size();
         ++token_idx) {
      const auto& raw_token = raw_sample->tokens[token_idx];
      append_token_for_sequence(
          seq, make_token(raw_token), token_idx, replace_fake_token);
      if (seq->error_status().has_value()) {
        break;
      }

      if (!raw_token.embeddings.empty()) {
        torch::Tensor embeddings = torch::tensor(raw_token.embeddings);
        seq->update_embeddings(embeddings);
      }
      // Speculative decoding may append an EOS token at the beginning,
      // followed by bonus tokens, causing the sequence stopping check to fail.
      if (!target.from_sample_slot && seq->finished()) {
        break;
      }
    }
    if (raw_sample->eagle_draft_input_.defined() &&
        !seq->error_status().has_value()) {
      seq->set_eagle_draft_input(raw_sample->eagle_draft_input_);
    }
  }
  finish_sample_output(action);
}

void BatchOutputHandler::process_sample_output(
    const std::vector<Sequence*>& sequences,
    const SampleOutput& sample_output,
    BatchOutputAction action) {
  const bool replace_fake_token = action == BatchOutputAction::COMMIT_PENDING;
  const bool has_next_tokens = sample_output.next_tokens.defined() &&
                               sample_output.next_tokens.numel() > 0;
  const bool next_tokens_are_spec_width =
      has_next_tokens && sample_output.next_tokens.dim() == 2;
  constexpr int64_t kSequenceAxis = 0;
  const auto& embeddings = sample_output.embeddings;
  if (embeddings.defined()) {
    const int64_t num_sequences = static_cast<int64_t>(sequences.size());
    CHECK_LE(num_sequences, embeddings.size(kSequenceAxis));
    if (!next_tokens_are_spec_width) {
      for (int64_t i = 0; i < num_sequences; ++i) {
        update_sequence_embedding(*sequences[i], embeddings[i]);
      }
    } else {
      CHECK_LE(num_sequences, sample_output.next_tokens.size(kSequenceAxis));
      for (int64_t i = 0; i < num_sequences; ++i) {
        const auto next_tokens = sample_output.next_tokens[i];
        const int64_t num_token_slots = next_tokens.numel();
        int64_t num_accepted = 0;
        while (num_accepted < num_token_slots &&
               next_tokens[num_accepted].item<int64_t>() >= 0) {
          ++num_accepted;
        }
        if (num_accepted == 0) {
          continue;
        }
        auto token_embeddings = embeddings[i];
        if (token_embeddings.dim() > 1) {
          token_embeddings = token_embeddings[num_accepted - 1];
        }
        update_sequence_embedding(*sequences[i], token_embeddings);
      }
    }
  }

  const size_t num_outputs =
      has_next_tokens
          ? static_cast<size_t>(sample_output.next_tokens.size(kSequenceAxis))
          : 0;
  for (size_t output_idx = 0; output_idx < output_targets_.size();
       ++output_idx) {
    const auto& target = output_targets_[output_idx];
    auto* seq = &target.sequence.get();
    if (seq->cancelled() || seq->error_status().has_value()) {
      continue;
    }

    if (!target.from_sample_slot && seq->finished()) {
      continue;
    }

    if (output_idx >= num_outputs) {
      if (target.from_sample_slot) {
        append_token_for_sequence(
            seq, make_empty_logprob_placeholder(*seq), 0, replace_fake_token);
      }
      continue;
    }

    if (next_tokens_are_spec_width) {
      const int64_t num_tokens = sample_output.next_tokens.size(1);
      bool appended_token = false;
      for (int64_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
        const Token token =
            sample_output.token_at(static_cast<int64_t>(output_idx), token_idx);
        if (token.id < 0) {
          break;
        }

        append_token_for_sequence(
            seq, token, static_cast<int32_t>(token_idx), replace_fake_token);
        appended_token = true;
        if (!target.from_sample_slot && seq->finished()) {
          break;
        }
      }

      if (!appended_token && target.from_sample_slot) {
        append_token_for_sequence(
            seq, make_empty_logprob_placeholder(*seq), 0, replace_fake_token);
      }
      continue;
    }

    const Token token =
        sample_output.token_at(static_cast<int64_t>(output_idx));

    append_token_for_sequence(seq, token, 0, replace_fake_token);
    if (sample_output.eagle_draft_input_.defined() &&
        !seq->error_status().has_value()) {
      seq->set_eagle_draft_input(
          sample_output.eagle_draft_input_.select(output_idx));
    }
  }
  finish_sample_output(action);
}

void BatchOutputHandler::finish_sample_output(BatchOutputAction action) {
  if (action == BatchOutputAction::COMMIT_PENDING) {
    output_targets_.clear();
  }
}

void BatchOutputHandler::append_token_for_sequence(Sequence* seq,
                                                   const Token& token,
                                                   int32_t token_idx,
                                                   bool replace_fake_token) {
  if (!replace_fake_token) {
    seq->append_token(token);
  } else if (!seq->cancelled()) {
    // truly update the real token if replace_fake_token
    seq->update_last_step_token(token, token_idx);
  }
}
}  // namespace xllm

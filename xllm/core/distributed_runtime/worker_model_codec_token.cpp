/* Copyright 2026 The xLLM Authors.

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

#include <cstdint>
#include <optional>
#include <utility>

#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/worker_model_codec.h"
#include "core/framework/speculative/eagle_draft_input_codec.h"
#include "core/runtime/forward_params.h"
#include "core/transport/token_output_layout.h"
#include "core/util/tensor_codec.h"
#include "core/util/tensor_helper.h"
#include "core/util/timer.h"
#include "core/util/utils.h"
#include "tensor.pb.h"
#include "worker.pb.h"

namespace xllm {
namespace {

constexpr size_t kMaxAttachmentBlockBytes = 0xFFFFFFFFULL - 100;

bool append_token(const Token& token,
                  const torch::Tensor& token_embeddings,
                  proto::SquenceOutput* sequence_output,
                  butil::IOBuf* attachment,
                  std::optional<size_t> embedding_offset = std::nullopt) {
  proto::Token* pb_token = sequence_output->add_tokens();
  pb_token->set_id(token.id);
  if (token.logprob.has_value()) {
    pb_token->set_logprob(token.logprob.value());
  } else {
    pb_token->set_empty(true);
  }
  pb_token->mutable_top_tokens()->Reserve(
      static_cast<int32_t>(token.top_tokens.size()));
  for (const int64_t top_token : token.top_tokens) {
    pb_token->add_top_tokens(top_token);
  }
  pb_token->mutable_top_logprobs()->Reserve(
      static_cast<int32_t>(token.top_logprobs.size()));
  for (const float top_logprob : token.top_logprobs) {
    pb_token->add_top_logprobs(top_logprob);
  }
  if (token_embeddings.defined()) {
    if (embedding_offset.has_value() ||
        (attachment != nullptr &&
         token_embeddings.nbytes() >= util::kMinAttachmentBytes)) {
      auto* slice = pb_token->mutable_embeddings()->mutable_attachment_slice();
      slice->set_offset(embedding_offset.has_value() ? *embedding_offset
                                                     : attachment->size());
      slice->set_count(token_embeddings.numel());
      if (embedding_offset.has_value()) {
        return true;
      }
      // Keep immutable source storage alive until BRPC releases the payload.
      return token_embeddings.nbytes() <= kMaxAttachmentBlockBytes &&
             attachment->append_user_data(token_embeddings.data_ptr(),
                                          token_embeddings.nbytes(),
                                          [token_embeddings](void*) {}) == 0;
    }
    Slice<float> embedding_slice = tensor_slice<float>(token_embeddings);
    ADD_VECTOR_TO_PROTO(pb_token->mutable_embeddings()->mutable_vals(),
                        embedding_slice);
  }
  return true;
}

template <typename Response>
bool decode_token_output(const Response& response,
                         RawForwardOutput& output,
                         const BinaryPayload* attachment) {
  Timer timer;
  EagleDraftInput draft_input;
  if (response.has_eagle_draft_input() &&
      !decode_eagle_draft_input(response.eagle_draft_input(),
                                attachment,
                                response.outputs_size(),
                                draft_input)) {
    LOG(ERROR) << "Invalid Eagle draft input in "
               << Response::descriptor()->name();
    return false;
  }
  RawForwardOutput decoded_output;
  decoded_output.expert_load_data.assign(response.expert_load_data().begin(),
                                         response.expert_load_data().end());
  decoded_output.json_object_errors.reserve(response.json_object_errors_size());
  for (const proto::JsonObjectOutputError& error :
       response.json_object_errors()) {
    decoded_output.json_object_errors.emplace_back(
        JsonObjectOutputError{error.sample_sequence_id(), error.message()});
  }
  decoded_output.prepared_token = response.prepared_token();
  decoded_output.outputs.reserve(response.outputs_size());
  for (const proto::SquenceOutput& sequence : response.outputs()) {
    RawSampleOutput sample;
    if (draft_input.defined()) {
      sample.eagle_draft_input_ =
          draft_input.select(decoded_output.outputs.size());
    }
    sample.tokens.reserve(sequence.tokens_size());
    for (const proto::Token& token : sequence.tokens()) {
      if (token.top_tokens_size() != token.top_logprobs_size()) {
        LOG(ERROR) << "Mismatched top-k token and logprob counts in "
                   << Response::descriptor()->name();
        return false;
      }
      RawToken decoded_token;
      decoded_token.id = token.id();
      if (token.lp_case() == proto::Token::kLogprob) {
        decoded_token.logprob = token.logprob();
      }
      decoded_token.top_tokens.assign(token.top_tokens().begin(),
                                      token.top_tokens().end());
      decoded_token.top_logprobs.assign(token.top_logprobs().begin(),
                                        token.top_logprobs().end());
      const auto& embeddings = token.embeddings();
      if (embeddings.has_attachment_slice()) {
        const auto& slice = embeddings.attachment_slice();
        if (attachment == nullptr || !embeddings.vals().empty() ||
            slice.count() == 0 || slice.offset() > attachment->size() ||
            slice.count() >
                (attachment->size() - slice.offset()) / sizeof(float)) {
          LOG(ERROR) << "Invalid embedding attachment in "
                     << Response::descriptor()->name();
          return false;
        }
        decoded_token.embeddings.resize(slice.count());
        if (!attachment->copy_to(slice.offset(),
                                 slice.count() * sizeof(float),
                                 decoded_token.embeddings.data())) {
          return false;
        }
      } else {
        decoded_token.embeddings.assign(embeddings.vals().begin(),
                                        embeddings.vals().end());
      }
      sample.tokens.emplace_back(std::move(decoded_token));
    }
    sample.mm_embeddings.reserve(sequence.mm_embeddings().tensors_size());
    for (const proto::Tensor& encoded_tensor :
         sequence.mm_embeddings().tensors()) {
      torch::Tensor tensor =
          attachment == nullptr
              ? util::proto_to_torch(encoded_tensor)
              : util::proto_to_torch(encoded_tensor, *attachment);
      if (!tensor.defined()) {
        LOG(ERROR) << "Failed to deserialize multimodal embedding tensor in "
                   << Response::descriptor()->name();
        return false;
      }
      sample.mm_embeddings.emplace_back(std::move(tensor));
    }
    sample.speculative_token_stats.num_accepted_draft_tokens_ =
        sequence.speculative_token_stats().accepted_tokens();
    sample.speculative_token_stats.proposed_tokens =
        sequence.speculative_token_stats().proposed_tokens();
    sample.speculative_token_stats.verified_rounds =
        sequence.speculative_token_stats().verified_rounds();
    decoded_output.outputs.emplace_back(std::move(sample));
  }
  output = std::move(decoded_output);
  COUNTER_ADD(proto_latency_seconds_proto2o, timer.elapsed_seconds());
  return true;
}

template <typename Response>
bool encode_token_output(
    const ForwardOutput& output,
    const std::vector<SpeculativeTokenStats>& speculative_token_stats,
    Response* response,
    butil::IOBuf* attachment) {
  if (response == nullptr || (attachment != nullptr && !attachment->empty())) {
    return false;
  }
  Timer timer;
  const auto sequence_count =
      host_sequence_output_count(output, speculative_token_stats);
  if (!sequence_count || !std::in_range<int32_t>(*sequence_count)) {
    LOG(ERROR) << "Invalid token output layout in "
               << Response::descriptor()->name();
    return false;
  }
  const auto num_seqs = static_cast<int32_t>(*sequence_count);
  const auto& sample = output.sample_output;
  const auto& next_tokens = sample.next_tokens;
  const auto& embeddings = sample.embeddings;
  const auto& mm_embeddings = sample.mm_embeddings;
  const bool speculative = next_tokens.defined() && next_tokens.dim() == 2;
  const bool has_tokens = next_tokens.defined() && next_tokens.numel() > 0;
  const bool has_embeddings = embeddings.defined();
  const int32_t sequence_token_count =
      speculative ? static_cast<int32_t>(next_tokens.size(/*dim=*/1)) : 1;

  butil::IOBuf encoded_attachment;
  butil::IOBuf* payload = attachment ? &encoded_attachment : nullptr;
  Response encoded_output;
  const size_t embedding_bytes =
      payload && has_embeddings && !speculative ? embeddings.nbytes() : 0;
  const bool attach_embedding_batch =
      embedding_bytes >= util::kMinAttachmentBytes &&
      embedding_bytes <= kMaxAttachmentBlockBytes;
  // Rank-two outputs emit every row. Reference the batch once instead of
  // retaining a Tensor owner and an IOBuf block for each small vector.
  if (attach_embedding_batch &&
      payload->append_user_data(embeddings.data_ptr(),
                                embedding_bytes,
                                [embeddings](void*) {}) != 0) {
    return false;
  }

  const auto& draft_input = sample.eagle_draft_input_;
  if (draft_input.defined() &&
      !encode_eagle_draft_input(
          draft_input, encoded_output.mutable_eagle_draft_input(), payload)) {
    LOG(ERROR) << "Failed to serialize Eagle draft input in "
               << Response::descriptor()->name();
    return false;
  }

  encoded_output.mutable_outputs()->Reserve(num_seqs);
  for (int32_t output_idx = 0; output_idx < num_seqs; ++output_idx) {
    auto* pb_seq_out = encoded_output.add_outputs();
    pb_seq_out->mutable_tokens()->Reserve(sequence_token_count);
    const auto sequence_embeddings =
        has_embeddings ? embeddings[output_idx] : embeddings;
    if (speculative) {
      for (int32_t i = 0; i < sequence_token_count; ++i) {
        const Token token = sample.token_at(output_idx, i);
        if (token.id < 0) {
          break;
        }
        if (!append_token(
                token,
                has_embeddings ? sequence_embeddings[i] : sequence_embeddings,
                pb_seq_out,
                payload)) {
          return false;
        }
      }
    } else {
      const Token token =
          has_tokens ? sample.token_at(output_idx) : Token(/*id=*/-1);
      const auto embedding_offset =
          attach_embedding_batch
              ? std::optional<size_t>(static_cast<size_t>(output_idx) *
                                      sequence_embeddings.nbytes())
              : std::nullopt;
      if (!append_token(token,
                        sequence_embeddings,
                        pb_seq_out,
                        payload,
                        embedding_offset)) {
        return false;
      }
    }
    if (output_idx < static_cast<int32_t>(mm_embeddings.size())) {
      const auto& tensors = mm_embeddings[output_idx];
      auto* encoded_embeddings = pb_seq_out->mutable_mm_embeddings();
      encoded_embeddings->mutable_tensors()->Reserve(
          static_cast<int32_t>(tensors.size()));
      for (const torch::Tensor& tensor : tensors) {
        if (!tensor.defined() || !tensor.device().is_cpu() ||
            !tensor.is_contiguous() ||
            !util::torch_to_proto(
                tensor, encoded_embeddings->add_tensors(), payload)) {
          return false;
        }
      }
    }
    if (!speculative_token_stats.empty()) {
      const SpeculativeTokenStats& stats =
          speculative_token_stats[static_cast<size_t>(output_idx)];
      proto::SpeculativeTokenStats* pb_stats =
          pb_seq_out->mutable_speculative_token_stats();
      pb_stats->set_accepted_tokens(stats.num_accepted_draft_tokens_);
      pb_stats->set_proposed_tokens(stats.proposed_tokens);
      pb_stats->set_verified_rounds(stats.verified_rounds);
    }
  }

  encoded_output.set_prepared_token(output.prepared_token);
  if (output.expert_load_data.defined()) {
    Slice<int64_t> expert_load_data_flattened_slice =
        tensor_slice<int64_t>(output.expert_load_data);
    ADD_VECTOR_TO_PROTO(encoded_output.mutable_expert_load_data(),
                        expert_load_data_flattened_slice);
  }

  for (const JsonObjectOutputError& error : output.json_object_errors) {
    proto::JsonObjectOutputError* pb_error =
        encoded_output.add_json_object_errors();
    pb_error->set_sample_sequence_id(error.sample_sequence_id);
    pb_error->set_message(error.message);
  }
  response->Swap(&encoded_output);
  if (attachment != nullptr) {
    attachment->swap(encoded_attachment);
  }
  COUNTER_ADD(proto_latency_seconds_o2proto, timer.elapsed_seconds());
  return true;
}

}  // namespace

bool encode_llm_output(const ForwardOutput& output,
                       const std::vector<SpeculativeTokenStats>& stats,
                       proto::LLMForwardResponse* response,
                       butil::IOBuf* attachment) {
  return encode_token_output(output, stats, response, attachment);
}

bool decode_llm_output(const proto::LLMForwardResponse& response,
                       RawForwardOutput& output,
                       const BinaryPayload* attachment) {
  return decode_token_output(response, output, attachment);
}

bool encode_vlm_output(const ForwardOutput& output,
                       const std::vector<SpeculativeTokenStats>& stats,
                       proto::VLMForwardResponse* response,
                       butil::IOBuf* attachment) {
  return encode_token_output(output, stats, response, attachment);
}

bool decode_vlm_output(const proto::VLMForwardResponse& response,
                       RawForwardOutput& output,
                       const BinaryPayload* attachment) {
  return decode_token_output(response, output, attachment);
}

}  // namespace xllm

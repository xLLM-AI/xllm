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
#include <limits>
#include <utility>

#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/worker_model_codec.h"
#include "core/runtime/forward_params.h"
#include "core/util/tensor_codec.h"
#include "core/util/tensor_helper.h"
#include "core/util/timer.h"
#include "core/util/utils.h"
#include "tensor.pb.h"
#include "worker.pb.h"

namespace xllm {
namespace {

constexpr size_t kMinAttachedBytes = 64 * 1024;
constexpr size_t kMaxAttachmentBlockBytes = 0xFFFFFFFFULL - 100;

void encode_token(const Token& token, proto::Token& encoded) {
  encoded.set_id(token.id);
  if (token.logprob.has_value()) {
    encoded.set_logprob(token.logprob.value());
  } else {
    encoded.set_empty(/*value=*/true);
  }
  if (!token.top_tokens.empty()) {
    auto* top_tokens = encoded.mutable_top_tokens();
    auto* top_logprobs = encoded.mutable_top_logprobs();
    ADD_VECTOR_TO_PROTO(top_tokens, token.top_tokens);
    ADD_VECTOR_TO_PROTO(top_logprobs, token.top_logprobs);
  }
}

bool encode_embedding(const torch::Tensor& embedding,
                      proto::Token& token,
                      butil::IOBuf* attachment) {
  const size_t bytes = attachment == nullptr ? 0 : embedding.nbytes();
  if (bytes >= kMinAttachedBytes) {
    auto* slice = token.mutable_embeddings()->mutable_attachment_slice();
    slice->set_offset(attachment->size());
    slice->set_count(embedding.numel());
    // Keep immutable source storage alive until BRPC releases the payload.
    return bytes <= kMaxAttachmentBlockBytes &&
           attachment->append_user_data(
               embedding.data_ptr(), bytes, [embedding](void*) {}) == 0;
  }
  auto* values = token.mutable_embeddings()->mutable_vals();
  const Slice<float> embedding_values = tensor_slice<float>(embedding);
  ADD_VECTOR_TO_PROTO(values, embedding_values);
  return true;
}

template <typename Response>
bool decode_token_output(const Response& response,
                         RawForwardOutput& output,
                         const BinaryPayload* attachment) {
  Timer timer;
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
    sample.tokens.reserve(sequence.tokens_size());
    for (const proto::Token& token : sequence.tokens()) {
      if (token.top_tokens_size() != token.top_logprobs_size()) {
        LOG(ERROR) << "Mismatched top-k token and logprob counts";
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
          LOG(ERROR) << "Invalid embedding attachment";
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
        LOG(ERROR) << "Failed to deserialize multimodal embedding tensor";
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
  const auto& next_tokens = output.sample_output.next_tokens;
  const auto& embeddings = output.sample_output.embeddings;
  const auto& mm_embeddings = output.sample_output.mm_embeddings;
  if (response == nullptr || (attachment != nullptr && !attachment->empty())) {
    return false;
  }
  butil::IOBuf encoded_attachment;
  Response encoded_output;
  Timer timer;
  const auto sequence_count = output.host_sequence_count();
  if (!sequence_count ||
      *sequence_count > std::numeric_limits<int32_t>::max() ||
      (!speculative_token_stats.empty() &&
       speculative_token_stats.size() !=
           static_cast<size_t>(*sequence_count))) {
    LOG(ERROR) << "Invalid forward output tensor layout.";
    return false;
  }
  const int32_t num_seqs = static_cast<int32_t>(*sequence_count);
  const bool speculative = next_tokens.defined() && next_tokens.dim() == 2;
  const bool has_tokens = next_tokens.defined() && next_tokens.numel() > 0;
  const size_t embedding_batch_bytes =
      attachment != nullptr && embeddings.defined() && !speculative
          ? embeddings.nbytes()
          : 0;
  const bool attach_embedding_batch =
      embedding_batch_bytes >= kMinAttachedBytes &&
      embedding_batch_bytes <= kMaxAttachmentBlockBytes;
  if (attach_embedding_batch) {
    // Rank-two outputs emit every row. Reference the batch once instead of
    // retaining a Tensor owner and an IOBuf block for each small vector.
    if (encoded_attachment.append_user_data(embeddings.data_ptr(),
                                            embedding_batch_bytes,
                                            [embeddings](void*) {}) != 0) {
      return false;
    }
  }

  const int32_t num_tokens =
      speculative ? static_cast<int32_t>(next_tokens.size(/*dim=*/1)) : 0;
  const size_t attached_embedding_width =
      attach_embedding_batch ? embeddings.size(/*dim=*/1) : 0;
  auto* token_attachment =
      attachment == nullptr ? nullptr : &encoded_attachment;
  encoded_output.mutable_outputs()->Reserve(num_seqs);
  for (int32_t output_idx = 0; output_idx < num_seqs; ++output_idx) {
    auto* pb_seq_out = encoded_output.add_outputs();
    if (speculative) {
      const auto curr_embeddings =
          embeddings.defined() ? embeddings[output_idx] : embeddings;
      pb_seq_out->mutable_tokens()->Reserve(num_tokens);
      for (int32_t i = 0; i < num_tokens; ++i) {
        const Token token = output.sample_output.token_at(output_idx, i);
        if (token.id < 0) {
          break;
        }
        auto& encoded = *pb_seq_out->add_tokens();
        encode_token(token, encoded);
        if (curr_embeddings.defined() &&
            !encode_embedding(curr_embeddings[i], encoded, token_attachment)) {
          return false;
        }
      }
    } else {
      const Token token = has_tokens ? output.sample_output.token_at(output_idx)
                                     : Token(/*id=*/-1);
      auto& encoded = *pb_seq_out->add_tokens();
      encode_token(token, encoded);
      if (attach_embedding_batch) {
        auto* slice = encoded.mutable_embeddings()->mutable_attachment_slice();
        slice->set_offset(output_idx * attached_embedding_width *
                          sizeof(float));
        slice->set_count(attached_embedding_width);
      } else if (embeddings.defined() &&
                 !encode_embedding(
                     embeddings[output_idx], encoded, token_attachment)) {
        return false;
      }
    }
    if (output_idx < static_cast<int32_t>(mm_embeddings.size())) {
      const auto& tensors = mm_embeddings[output_idx];
      pb_seq_out->mutable_mm_embeddings()->mutable_tensors()->Reserve(
          static_cast<int32_t>(tensors.size()));
      for (const torch::Tensor& tensor : tensors) {
        if (!tensor.defined() || !tensor.device().is_cpu() ||
            !tensor.is_contiguous()) {
          return false;
        }
        proto::Tensor* encoded_tensor =
            pb_seq_out->mutable_mm_embeddings()->add_tensors();
        const bool use_attachment =
            attachment != nullptr && tensor.nbytes() >= kMinAttachedBytes;
        if (!(use_attachment ? util::torch_to_proto(
                                   tensor, encoded_tensor, encoded_attachment)
                             : util::torch_to_proto(tensor, encoded_tensor))) {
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
  const auto& expert_load = output.expert_load_data;
  if (expert_load.defined()) {
    const Slice<int64_t> expert_load_data_flattened_slice =
        tensor_slice<int64_t>(expert_load);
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

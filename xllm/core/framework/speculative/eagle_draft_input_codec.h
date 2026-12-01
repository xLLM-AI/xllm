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

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "core/framework/speculative/eagle_draft_input.h"
#include "core/util/tensor_codec.h"
#include "tensor.pb.h"

namespace xllm {

inline bool encode_eagle_draft_input(const EagleDraftInput& draft_input,
                                     proto::EagleDraftInput* output,
                                     butil::IOBuf* attachment) {
  const auto encode = [attachment](const torch::Tensor& tensor,
                                   proto::Tensor* field) {
    constexpr size_t kAttachmentThreshold = 64 * 1024;
    return attachment != nullptr && tensor.defined() &&
                   tensor.nbytes() >= kAttachmentThreshold
               ? util::torch_to_proto(tensor, field, *attachment)
               : util::torch_to_proto(tensor, field);
  };
  return encode(draft_input.draft_token_ids_,
                output->mutable_draft_token_ids()) &&
         encode(draft_input.draft_hidden_states_,
                output->mutable_draft_hidden_states()) &&
         (!draft_input.draft_logits_.defined() ||
          encode(draft_input.draft_logits_, output->mutable_draft_logits()));
}

inline bool decode_eagle_draft_input(const proto::EagleDraftInput& input,
                                     const BinaryPayload* attachment,
                                     int64_t num_sequences,
                                     EagleDraftInput& draft_input) {
  const auto valid_matrix = [num_sequences](const proto::Tensor& tensor) {
    const std::string& dtype = tensor.datatype();
    return tensor.shape_size() == 2 &&
           tensor.shape(/*index=*/0) == num_sequences &&
           tensor.shape(/*index=*/1) > 0 &&
           (dtype == "FP16" || dtype == "BF16" || dtype == "FP32" ||
            dtype == "FP64");
  };
  const auto& token_ids = input.draft_token_ids();
  const auto& hidden_states = input.draft_hidden_states();
  const bool has_draft_logits = input.has_draft_logits();
  if (token_ids.shape_size() != 1 ||
      token_ids.shape(/*index=*/0) != num_sequences ||
      (token_ids.datatype() != "INT32" && token_ids.datatype() != "UINT32") ||
      !valid_matrix(hidden_states) ||
      (has_draft_logits && !valid_matrix(input.draft_logits()))) {
    return false;
  }

  const auto decode = [attachment](const proto::Tensor& tensor) {
    return attachment == nullptr ? util::proto_to_torch(tensor)
                                 : util::proto_to_torch(tensor, *attachment);
  };
  EagleDraftInput decoded;
  decoded.draft_token_ids_ = decode(token_ids);
  if (!decoded.draft_token_ids_.defined()) {
    return false;
  }
  decoded.draft_hidden_states_ = decode(hidden_states);
  if (!decoded.draft_hidden_states_.defined()) {
    return false;
  }
  if (has_draft_logits) {
    decoded.draft_logits_ = decode(input.draft_logits());
    if (!decoded.draft_logits_.defined()) {
      return false;
    }
  }
  draft_input = std::move(decoded);
  return true;
}

}  // namespace xllm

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

#include "core/framework/speculative/eagle_draft_input_codec.h"

#include <cstddef>
#include <string>
#include <utility>

#include "core/framework/speculative/eagle_draft_input.h"
#include "core/util/tensor_codec.h"
#include "tensor.pb.h"

namespace xllm {

bool encode_eagle_draft_input(const EagleDraftInput& draft_input,
                              proto::EagleDraftInput* output,
                              butil::IOBuf* attachment) {
  return util::torch_to_proto(
             draft_input.token_ids_, output->mutable_token_ids(), attachment) &&
         util::torch_to_proto(draft_input.hidden_states_,
                              output->mutable_hidden_states(),
                              attachment);
}

bool decode_eagle_draft_input(const proto::EagleDraftInput& input,
                              const BinaryPayload* attachment,
                              int64_t num_sequences,
                              EagleDraftInput& draft_input) {
  const auto& token_ids = input.token_ids();
  const auto& hidden_states = input.hidden_states();
  const std::string& dtype = hidden_states.datatype();
  if (token_ids.shape_size() != 1 ||
      token_ids.shape(/*index=*/0) != num_sequences ||
      (token_ids.datatype() != "INT32" && token_ids.datatype() != "UINT32") ||
      hidden_states.shape_size() != 2 ||
      hidden_states.shape(/*index=*/0) != num_sequences ||
      hidden_states.shape(/*index=*/1) <= 0 ||
      (dtype != "FP16" && dtype != "BF16" && dtype != "FP32" &&
       dtype != "FP64")) {
    return false;
  }

  const auto decode = [attachment](const proto::Tensor& tensor) {
    return attachment == nullptr ? util::proto_to_torch(tensor)
                                 : util::proto_to_torch(tensor, *attachment);
  };
  EagleDraftInput decoded;
  decoded.token_ids_ = decode(token_ids);
  if (!decoded.token_ids_.defined()) {
    return false;
  }
  decoded.hidden_states_ = decode(hidden_states);
  if (!decoded.hidden_states_.defined()) {
    return false;
  }
  draft_input = std::move(decoded);
  return true;
}

}  // namespace xllm

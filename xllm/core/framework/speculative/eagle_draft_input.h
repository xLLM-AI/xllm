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

#include <torch/types.h>

#include <cstdint>

#include "core/util/tensor_helper.h"

namespace xllm {

class EagleDraftInput final {
 public:
  torch::Tensor draft_token_ids_;
  torch::Tensor draft_hidden_states_;

  bool defined() const { return draft_token_ids_.defined(); }

  bool has_sequences(int64_t num_sequences) const {
    return defined() && draft_token_ids_.dim() == 1 &&
           draft_token_ids_.size(/*dim=*/0) == num_sequences &&
           draft_token_ids_.scalar_type() == torch::kInt &&
           draft_hidden_states_.defined() && draft_hidden_states_.dim() == 2 &&
           draft_hidden_states_.size(/*dim=*/0) == num_sequences &&
           draft_hidden_states_.size(/*dim=*/1) > 0 &&
           draft_hidden_states_.is_floating_point();
  }

  EagleDraftInput select(int64_t sequence_index) const {
    return {
        draft_token_ids_.narrow(/*dim=*/0, sequence_index, /*length=*/1),
        draft_hidden_states_.narrow(/*dim=*/0, sequence_index, /*length=*/1)};
  }

  EagleDraftInput to(const torch::Device& device) const {
    return {safe_to(draft_token_ids_, device, /*non_blocking=*/true),
            safe_to(draft_hidden_states_, device, /*non_blocking=*/true)};
  }
};

}  // namespace xllm

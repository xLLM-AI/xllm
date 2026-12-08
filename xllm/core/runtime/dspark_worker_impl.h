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

#include <utility>

#include "runtime/dflash_worker_impl.h"

namespace xllm {

template <typename TargetInput>
class DSparkWorkerImpl final : public DFlashWorkerImpl<TargetInput> {
 public:
  using DFlashWorkerImpl<TargetInput>::DFlashWorkerImpl;

 protected:
  void prepare_target_input(TargetInput& input) override;
  bool uses_request_row_draft_kv() const override;
  bool prepare_context_kv_write(const TargetInput& input,
                                torch::Tensor& hidden,
                                torch::Tensor& positions,
                                torch::Tensor& slots) const override;

  torch::Tensor build_draft_logits_indices(int32_t num_requests) const override;

  using DFlashWorkerImpl<TargetInput>::draft_impl_;
  using DFlashWorkerImpl<TargetInput>::impl_;
  using DFlashWorkerImpl<TargetInput>::draft_vocab_;
  using DFlashWorkerImpl<TargetInput>::options_;
  using DFlashWorkerImpl<TargetInput>::prepare_stream_;
  using DFlashWorkerImpl<TargetInput>::anchor_token_ids;
  using DFlashWorkerImpl<TargetInput>::maybe_broadcast_spec_tokens;
  using DFlashWorkerImpl<TargetInput>::make_draft_query_input;
  using DFlashWorkerImpl<TargetInput>::prepare_query_inputs;
  using DFlashWorkerImpl<TargetInput>::prepare_validate_inputs;
  using DFlashWorkerImpl<TargetInput>::run_draft_forward;
  using DFlashWorkerImpl<TargetInput>::device_;

  std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const TargetInput& input,
      TargetInput& validate_input,
      LlmForwardInput& draft_forward_input) override;

 private:
  friend class DSparkInputPaddingTest;
};

}  // namespace xllm

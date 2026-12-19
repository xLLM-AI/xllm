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

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "runtime/dflash_worker_impl.h"

namespace xllm {

class DSparkWorkerImpl final : public DFlashWorkerImpl {
 public:
  using DFlashWorkerImpl::DFlashWorkerImpl;

  ~DSparkWorkerImpl() override;

 protected:
  std::optional<ForwardOutput> step_decode(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_empty(const ForwardInput& input) override;
  std::optional<ForwardOutput> step_prefill(const ForwardInput& input) override;

  std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      const ForwardInput& input,
      ForwardInput& validate_input,
      ForwardInput& draft_forward_input) override;

 private:
  struct PendingVerification {
    std::vector<int32_t> embedding_ids;
    std::vector<std::string> request_ids;
    torch::Tensor tokens;
    torch::Tensor host_tokens;
    StreamEventPtr ready;
  };

  struct SubmittedDraft {
    ForwardInput input;
    torch::Tensor logits;
  };

  void publish_verification();
  bool can_continue_on_device(const ForwardInput& input) const;
  SubmittedDraft submit_draft(const ForwardInput& input,
                              const torch::Tensor& accepted_tokens = {});
  std::pair<torch::Tensor, torch::Tensor> sample_draft(
      const ForwardInput& input,
      ForwardInput& validate_input,
      const SubmittedDraft& draft);
  std::optional<ForwardOutput> verify_draft(const ForwardInput& input,
                                            SubmittedDraft draft);

  bool commit_verified_slots(const ForwardInput& input,
                             const ForwardInput& verify_input,
                             ForwardOutput& target_output,
                             torch::Tensor& accepted_tokens);

  std::optional<PendingVerification> pending_;
};

}  // namespace xllm

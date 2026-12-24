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

#include <string>
#include <utility>

#include "runtime/dflash_worker_impl.h"

namespace xllm {

class DSparkWorkerImpl final : public DFlashWorkerImpl {
 public:
  using DFlashWorkerImpl::DFlashWorkerImpl;

 private:
  void init_draft_state() override;

  std::optional<ForwardOutput> run_draft_and_verify(
      const ForwardInput& input) override;

  std::pair<torch::Tensor, torch::Tensor> run_decode_draft(
      ForwardInput& input,
      ForwardInput& validate_input,
      ForwardInput& draft_forward_input);

  bool commit_verified_slots(const ForwardInput& input,
                             const ForwardInput& verify_input,
                             ForwardOutput& target_output,
                             torch::Tensor& accepted_tokens);

  bool use_greedy_target_ = false;
  bool reuse_verify_slots_ = false;
  bool use_markov_sampler_ = false;
};

}  // namespace xllm

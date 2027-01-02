/* Copyright 2027 The xLLM Authors.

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

#include <torch/library.h>

#include <string>

#include "csrc/ascendc/greedy_rejection_sample/greedy_rejection_sample.h"

namespace xllm::kernel::npu {
namespace {

torch::Tensor greedy_rejection_sample(const torch::Tensor& draft_token_ids,
                                      const torch::Tensor& target_token_ids,
                                      const torch::Tensor& bonus_token_ids) {
  const GreedyRejectionSampleInputs inputs{
      draft_token_ids, target_token_ids, bonus_token_ids};
  const std::string error = validate_greedy_rejection_inputs(inputs);
  if (!error.empty()) {
    C10_THROW_ERROR(ValueError, error);
  }
  return run_greedy_rejection_sample(inputs);
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def(
      "greedy_rejection_sample(Tensor draft_token_ids, "
      "Tensor target_token_ids, Tensor bonus_token_ids) -> Tensor",
      &greedy_rejection_sample);
}

}  // namespace
}  // namespace xllm::kernel::npu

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

#include "core/kernels/npu/ascendc/greedy_prefix_verify.h"

#include <glog/logging.h>

#include <string>

#include "csrc/ascendc/greedy_prefix_verify/verify_inputs.h"

namespace xllm::kernel::npu {

torch::Tensor greedy_prefix_verify(const torch::Tensor& draft,
                                   const torch::Tensor& target,
                                   const torch::Tensor& bonus) {
  const GreedyPrefixVerifyInputs inputs{draft, target, bonus};
  const std::string error = validate_greedy_prefix_inputs(inputs);
  CHECK(error.empty()) << error;
  return run_greedy_prefix_verify(inputs);
}

}  // namespace xllm::kernel::npu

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

#pragma once

#include <torch/types.h>

#include <string>

namespace xllm::kernel::npu {

// The native sampler and the standalone Torch binding report invalid inputs
// differently. Both validate the same layout before launching on the current
// stream.
struct GreedyPrefixVerifyInputs {
  const torch::Tensor& draft;
  const torch::Tensor& target;
  const torch::Tensor& bonus;
};

std::string validate_greedy_prefix_inputs(
    const GreedyPrefixVerifyInputs& inputs);
torch::Tensor run_greedy_prefix_verify(const GreedyPrefixVerifyInputs& inputs);

}  // namespace xllm::kernel::npu

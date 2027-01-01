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

namespace xllm::kernel::npu {

// Verify greedy token IDs without changing input layouts. Each input is int32
// or int64 with values representable as int32. The output is int32.
// Inputs are on the same NPU:
// draft/target [batch, width], bonus [batch, 1].
// The first rejected position holds the target token as its replacement;
// every later position (including the bonus slot) is -1.
torch::Tensor greedy_prefix_verify(const torch::Tensor& draft,
                                   const torch::Tensor& target,
                                   const torch::Tensor& bonus);

}  // namespace xllm::kernel::npu

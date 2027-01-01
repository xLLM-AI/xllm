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

#include <cstdint>

namespace xllm::kernel::npu {

struct GreedyPrefixVerifyParams {
  uint32_t batch;
  uint32_t width;
  uint32_t draft_row_stride;
  uint32_t draft_col_stride;
  uint32_t target_row_stride;
  uint32_t target_col_stride;
  uint32_t bonus_row_stride;
};

void launch_greedy_prefix_verify(int32_t* draft,
                                 int32_t* target,
                                 const int32_t* bonus,
                                 int32_t* output,
                                 GreedyPrefixVerifyParams params,
                                 uint32_t blocks,
                                 void* stream);

}  // namespace xllm::kernel::npu

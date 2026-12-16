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

#include "core/kernels/npu/xllm_ops/row_col_int8_quant/aclnn/op_kernel/kernel_impl.h"

extern "C" __global__ __aicore__ void row_col_stats(GM_ADDR x,
                                                    GM_ADDR pr,
                                                    GM_ADDR pc,
                                                    uint32_t rows,
                                                    uint32_t cols) {
  RowColStatsKernel stats;
  stats.init(x, pr, pc, rows, cols);
  stats.process();
}

extern "C" void row_col_stats_launch(uint32_t blocks,
                                     void* stream,
                                     uint8_t* x,
                                     uint8_t* pr,
                                     uint8_t* pc,
                                     uint32_t rows,
                                     uint32_t cols) {
  row_col_stats<<<blocks, nullptr, stream>>>(x, pr, pc, rows, cols);
}

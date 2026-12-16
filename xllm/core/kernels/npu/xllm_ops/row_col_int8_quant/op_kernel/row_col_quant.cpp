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

extern "C" __global__ __aicore__ void row_col_quant(GM_ADDR x,
                                                    GM_ADDR r,
                                                    GM_ADDR c,
                                                    GM_ADDR qr,
                                                    GM_ADDR qc,
                                                    uint32_t rows,
                                                    uint32_t cols) {
  RowColQuantKernel quant;
  quant.init(x, r, c, qr, qc, rows, cols);
  quant.process();
}

extern "C" void row_col_quant_launch(uint32_t blocks,
                                     void* stream,
                                     uint8_t* x,
                                     uint8_t* r,
                                     uint8_t* c,
                                     uint8_t* qr,
                                     uint8_t* qc,
                                     uint32_t rows,
                                     uint32_t cols) {
  row_col_quant<<<blocks, nullptr, stream>>>(x, r, c, qr, qc, rows, cols);
}

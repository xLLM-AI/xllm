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

#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <stdexcept>
#include <tuple>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm::kernel::npu {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
row_col_int8_quant(const torch::Tensor& x) {
  if (!x.defined() || x.device().type() != torch::DeviceType::PrivateUse1 ||
      x.scalar_type() != torch::kFloat16 || x.dim() != 2 ||
      !x.is_contiguous()) {
    throw std::invalid_argument(
        "row_col_int8_quant expects x to be a contiguous FP16 NPU matrix");
  }
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows < 1 || rows > 4096 || cols < 2 || cols > 4096 || cols % 2 != 0) {
    throw std::invalid_argument(
        "row_col_int8_quant expects x with 1..4096 rows and an even number "
        "of columns in 2..4096");
  }

  const c10_npu::NPUGuard guard(x.device());
  // Packed tensors can have the same logical strides as an ND matrix.
  if (at_npu::native::custom_ops::get_npu_format(x) != ACL_FORMAT_ND) {
    throw std::invalid_argument("row_col_int8_quant requires ND storage for x");
  }

  const auto quant = x.options().dtype(torch::kInt8);
  const auto stats = x.options().dtype(torch::kFloat32);
  torch::Tensor q_row = torch::empty(x.sizes(), quant);
  torch::Tensor q_col = torch::empty(x.sizes(), quant);
  torch::Tensor row_max = torch::empty({rows}, stats);
  torch::Tensor col_max = torch::empty({cols}, stats);

  // The input may have been allocated on a different stream.
  c10_npu::NPUCachingAllocator::recordStream(
      x.storage().data_ptr(), c10_npu::getCurrentNPUStream(x.device().index()));
  EXEC_NPU_CMD(aclnnRowColInt8Quant, x, q_row, q_col, row_max, col_max);
  return {q_row, q_col, row_max, col_max};
}

}  // namespace xllm::kernel::npu

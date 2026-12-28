/* Copyright 2025-2026 The xLLM Authors.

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

#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <optional>

#include "csrc/npu/aclnn/pytorch_npu_helper.hpp"
#include "xllm_ops_api.h"

namespace xllm::kernel::npu {

namespace {

constexpr int64_t kInt4NumsInInt32Space = 8;

int64_t get_tensor_npu_format(const torch::Tensor& tensor) {
#ifdef TORCH_HIGHER_THAN_PTA6
  return at_npu::native::get_npu_format(tensor);
#else
  return at_npu::native::NPUNativeFunctions::get_npu_format(tensor);
#endif
}

torch::Tensor apply_int4_quantize(const torch::Tensor& self,
                                  const torch::Tensor& scales,
                                  const torch::Tensor& zero_points,
                                  int64_t axis) {
  TORCH_CHECK(self.dim() >= 1, "input dim must be >= 1 for int4 quantize.");

  auto output_shape = self.sizes().vec();
  const int64_t last_dim = self.dim() - 1;
  TORCH_CHECK(output_shape[last_dim] % kInt4NumsInInt32Space == 0,
              "input shape last dim must be divisible by 8 for int4 "
              "quantize, got ",
              output_shape[last_dim]);
  output_shape[last_dim] /= kInt4NumsInInt32Space;

  const auto output_options = self.options().dtype(at::kInt);
  torch::Tensor result;
  const int64_t npu_format = get_tensor_npu_format(self);
  if (npu_format == ACL_FORMAT_FRACTAL_NZ) {
    result = at_npu::native::empty_with_format(
        output_shape, output_options, ACL_FORMAT_FRACTAL_NZ, true);
  } else {
    result = at_npu::native::OpPreparation::apply_tensor_without_format(
        output_shape, output_options);
  }

  const bool sqrt_mode = false;
  const std::optional<torch::Tensor> zero_points_opt =
      zero_points.defined() ? std::optional<torch::Tensor>(zero_points)
                            : std::nullopt;
  // Keep the same behavior as torch_npu.npu_quantize(..., div_mode=false):
  // if AscendQuantV3 exists, force axis to -1 unless the caller passed a value
  // lower than -1.
  const int64_t ascend_quant_axis = axis < -1 ? axis : -1;
  static const bool has_ascend_quant_v3 =
      aclnn::detail::get_op_api_func_addr("aclnnAscendQuantV3") != nullptr &&
      aclnn::detail::get_op_api_func_addr(
          "aclnnAscendQuantV3GetWorkspaceSize") != nullptr;
  constexpr const char* kRoundMode = "round";
  if (has_ascend_quant_v3) {
    EXEC_NPU_CMD(aclnnAscendQuantV3,
                 self,
                 scales,
                 zero_points_opt,
                 sqrt_mode,
                 kRoundMode,
                 at::kInt,
                 ascend_quant_axis,
                 result);
  } else {
    EXEC_NPU_CMD(aclnnAscendQuant,
                 self,
                 scales,
                 zero_points_opt,
                 sqrt_mode,
                 kRoundMode,
                 at::kInt,
                 result);
  }
  return result;
}

}  // namespace

torch::Tensor quantize_per_tensor(const torch::Tensor& self,
                                  const torch::Tensor& scales,
                                  const torch::Tensor& zero_points,
                                  at::ScalarType dtype,
                                  int64_t axis) {
  if (dtype == at::ScalarType::QUInt4x2) {
    return apply_int4_quantize(self, scales, zero_points, axis);
  }

  at::ScalarType output_dtype = at::kInt;
  if (dtype == at::ScalarType::QInt8) {
    output_dtype = at::kChar;
  } else if (dtype == at::ScalarType::QUInt8) {
    output_dtype = at::kByte;
  } else if (dtype == at::ScalarType::QInt32) {
    output_dtype = at::kInt;
  }

  torch::Tensor result =
      at::empty(self.sizes().vec(), self.options().dtype(output_dtype));
  EXEC_NPU_CMD(
      aclnnQuantize, self, scales, zero_points, output_dtype, axis, result);
  return result;
}

}  // namespace xllm::kernel::npu

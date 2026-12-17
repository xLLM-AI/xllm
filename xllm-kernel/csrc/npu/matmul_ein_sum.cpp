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

#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <torch/library.h>
#include <torch/types.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <algorithm>
#include <cstdint>

#include "csrc/npu/ascendc_api.h"
#include "csrc/npu/base_format.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

const AscendcApi& projection_api() {
  static const auto api =
      load_ascendc_api("aclnnXllmKernelPpMatmulEinsum",
                       "aclnnXllmKernelPpMatmulEinsumGetWorkspaceSize");
  return api;
}

void GetApiFunc(const char* /*api_name*/,
                const char* /*workspace_name*/,
                void*& launch,
                void*& workspace) {
  const auto& api = projection_api();
  launch = api.launch;
  workspace = api.workspace;
}

void prepare_matmul_ein_sum() { projection_api(); }

// Invalid Python arguments must raise before launch and leave out untouched.
void check_base_format(const torch::Tensor& tensor) {
  TORCH_CHECK(is_base_format(at_npu::native::get_npu_format(tensor)),
              "MLA projection requires ND/base format");
}

void check_operands(const torch::Tensor& input, const torch::Tensor& weight) {
  TORCH_CHECK(
      input.device().is_privateuseone() && input.device() == weight.device(),
      "MLA projection requires operands on the same NPU");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16,
              "MLA projection requires BF16 operands");
  TORCH_CHECK(input.dim() == 3 && weight.dim() == 3 && input.numel() &&
                  weight.numel() && input.size(1) == weight.size(0) &&
                  input.size(2) == weight.size(1),
              "Expected nonempty [T,H,D] input and [H,D,O] weight");
  if (!input.is_contiguous()) {
    TORCH_CHECK(
        input.stride(2) == 1 && input.stride(1) >= input.size(2) &&
            input.stride(1) <= UINT32_MAX && input.stride(0) <= UINT32_MAX &&
            input.stride(0) >=
                (input.size(1) - 1) * input.stride(1) + input.size(2),
        "Expected contiguous features and non-overlapping heads and tokens");
  }
  TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  check_base_format(input);
  check_base_format(weight);
}

void check_input_overlap(const torch::Tensor& input, const torch::Tensor& out) {
  if (input.is_contiguous()) {
    torch::assert_no_overlap(out, input);
  } else if (input.is_alias_of(out)) {
    // PyTorch cannot classify overlap for padded views. The last input row
    // starting before the end of out also has the largest end offset.
    const int64_t begin = out.storage_offset() - input.storage_offset();
    const int64_t last = begin + out.numel() - 1;
    if (last >= 0) {
      const int64_t token = std::min(last / input.stride(0), input.size(0) - 1);
      const int64_t offset = token * input.stride(0);
      const int64_t head =
          std::min((last - offset) / input.stride(1), input.size(1) - 1);
      TORCH_CHECK(offset + head * input.stride(1) + input.size(2) <= begin,
                  "input and out must not refer to a single memory location");
    }
  }
}

void run_projection(const torch::Tensor& input,
                    const torch::Tensor& weight,
                    torch::Tensor& output) {
  EXEC_NPU_CMD_EXT(aclnnXllmKernelPpMatmulEinsum, input, weight, output);
}

torch::Tensor matmul_ein_sum(const torch::Tensor& input,
                             const torch::Tensor& weight) {
  check_operands(input, weight);
  const torch::DeviceGuard guard(input.device());
  torch::Tensor output = torch::empty(
      {input.size(0), input.size(1), weight.size(2)}, input.options());
  run_projection(input, weight, output);
  return output;
}

torch::Tensor matmul_ein_sum_out(const torch::Tensor& input,
                                 const torch::Tensor& weight,
                                 torch::Tensor& output) {
  check_operands(input, weight);
  TORCH_CHECK(output.device() == input.device() &&
                  output.scalar_type() == input.scalar_type(),
              "out must have the same device and dtype as input");
  TORCH_CHECK(
      output.sizes().equals({input.size(0), input.size(1), weight.size(2)}) &&
          output.is_contiguous(),
      "out must be contiguous [T,H,O]");
  check_base_format(output);
  check_input_overlap(input, output);
  torch::assert_no_overlap(output, weight);
  const torch::DeviceGuard guard(input.device());
  run_projection(input, weight, output);
  return output;
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def("prepare_matmul_ein_sum() -> ()", &prepare_matmul_ein_sum);
  m.def("matmul_ein_sum(Tensor input, Tensor weight) -> Tensor");
  m.def(
      "matmul_ein_sum_out(Tensor input, Tensor weight, Tensor(a!) out) -> "
      "Tensor(a!)");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl("matmul_ein_sum", TORCH_FN(matmul_ein_sum));
  m.impl("matmul_ein_sum_out", TORCH_FN(matmul_ein_sum_out));
}

}  // namespace
}  // namespace xllm_kernel

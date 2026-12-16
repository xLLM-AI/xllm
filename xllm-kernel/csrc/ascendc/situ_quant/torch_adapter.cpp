// Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "csrc/ascendc/situ_quant/launch.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace {
std::tuple<at::Tensor, at::Tensor> situ_quant(
    const at::Tensor& x,
    double beta,
    std::optional<double> linear_beta) {
  TORCH_CHECK_VALUE(
      x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.strides()[1] == 1,
      /*msg=*/"SiTU requires channel-contiguous BF16 rows");
  const auto token_count = x.sizes()[0];
  const auto intermediate_size = x.sizes()[1] / 2;
  TORCH_CHECK_VALUE(
      intermediate_size > 0 && intermediate_size <= 4096 &&
          x.sizes()[1] % 128 == 0 &&
          token_count * x.strides()[0] <= UINT32_MAX && beta > 0 &&
          (!linear_beta || *linear_beta > 0),
      /*msg=*/"Invalid SiTU activation shape or clipping parameters");
  const c10::DeviceGuard guard(x.device());
  auto output = at::empty({token_count, intermediate_size},
                          x.options().dtype(/*dtype=*/at::kChar));
  auto scales =
      at::empty({token_count}, x.options().dtype(/*dtype=*/at::kFloat));
  if (token_count) {
    auto stream = c10_npu::getCurrentNPUStream(x.device().index());
    launch_situ_quant(stream.stream(/*need_empty=*/true),
                      static_cast<uint8_t*>(x.data_ptr()),
                      static_cast<uint8_t*>(output.data_ptr()),
                      static_cast<uint8_t*>(scales.data_ptr()),
                      token_count,
                      intermediate_size,
                      x.strides()[0],
                      beta,
                      linear_beta.value_or(0));
  }
  return {output, scales};
}

TORCH_LIBRARY_FRAGMENT(xllm_kernel, m) {
  m.def(
      /*schema=*/
      "situ_quant(Tensor x, float beta, float? linear_beta) -> (Tensor, "
      "Tensor)");
}

TORCH_LIBRARY_IMPL(xllm_kernel, PrivateUse1, m) {
  m.impl(/*name=*/"situ_quant", TORCH_FN(situ_quant));
}
}  // namespace

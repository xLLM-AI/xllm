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

#include <torch/custom_class.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "acl/acl.h"
#include "core/kernels/npu/xllm_ops/row_col_int8_quant/include/api.h"
#include "core/kernels/npu/xllm_ops/row_col_int8_quant/op_host/binding.h"

namespace xllm::kernel::npu::row_col_int8_quant {

void validate_input(const torch::Tensor& x) {
  if (x.device().type() != torch::DeviceType::PrivateUse1 ||
      x.scalar_type() != torch::kFloat16 || x.dim() != 2 ||
      !x.is_contiguous()) {
    throw std::invalid_argument("expected a contiguous FP16 matrix on NPU");
  }
  // FRACTAL_NZ can have the same logical strides as an ND matrix.
  if (at_npu::native::get_npu_format(x) != ACL_FORMAT_ND) {
    throw std::invalid_argument("x must have ND storage");
  }
  if (x.size(0) < 1 || x.size(0) > 4096 || x.size(1) < 2 || x.size(1) > 4096 ||
      x.size(1) % 2 != 0) {
    throw std::invalid_argument(
        "expected 1 <= M <= 4096 and even 2 <= N <= 4096");
  }
}

Outputs allocate_outputs(const torch::Tensor& x) {
  const auto quant = x.options().dtype(torch::kInt8);
  const auto stats = x.options().dtype(torch::kFloat32);
  return {torch::empty(x.sizes(), quant),
          torch::empty(x.sizes(), quant),
          torch::empty({x.size(0)}, stats),
          torch::empty({x.size(1)}, stats)};
}

namespace {

constexpr uint32_t kVectorCores = 48;

uint8_t* address(const torch::Tensor& tensor) {
  return static_cast<uint8_t*>(tensor.data_ptr());
}

class DirectPlan final : public torch::CustomClassHolder {
 public:
  explicit DirectPlan(torch::Tensor x) : x_(std::move(x)) {
    validate_input(x_);
    c10_npu::NPUGuard guard(x_.device());
    rows_ = static_cast<uint32_t>(x_.size(0));
    cols_ = static_cast<uint32_t>(x_.size(1));
    const uint32_t row_tiles = (rows_ + 63) / 64;
    const uint32_t col_tiles = (cols_ + 255) / 256;
    tiles_ = row_tiles * col_tiles;
    blocks_ = std::min(kVectorCores, tiles_);
    merge_blocks_ = std::min(kVectorCores, row_tiles + col_tiles);
    outputs_ = allocate_outputs(x_);
    partial_ = torch::empty({tiles_ * (64 + 256)},
                            x_.options().dtype(torch::kFloat32));
  }

  Outputs outputs() const { return outputs_; }
  int64_t workspace_bytes() const { return partial_.nbytes(); }

  Outputs run() const {
    // The caller retains the input and may have changed its layout since
    // prepare().
    validate_input(x_);
    if (x_.size(0) != rows_ || x_.size(1) != cols_ ||
        x_.device() != partial_.device()) {
      throw std::invalid_argument("input changed after prepare");
    }
    c10_npu::NPUGuard guard(x_.device());
    const auto stream = c10_npu::getCurrentNPUStream(x_.device().index());
    const auto raw_stream = stream.stream(false);
    const auto& [qr, qc, r, c] = outputs_;
    for (const torch::Tensor* tensor : {&x_, &qr, &qc, &r, &c, &partial_}) {
      c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(),
                                                 stream);
    }

    // Only capture addresses and scalar metadata in the asynchronous command.
    uint8_t* pr = address(partial_);
    uint8_t* pc = pr + tiles_ * 64 * sizeof(float);
    auto submit = [x = address(x_),
                   q_row = address(qr),
                   q_col = address(qc),
                   row_max = address(r),
                   col_max = address(c),
                   pr,
                   pc,
                   raw_stream,
                   rows = rows_,
                   cols = cols_,
                   blocks = blocks_,
                   merge_blocks = merge_blocks_]() -> int {
      row_col_stats_launch(blocks, raw_stream, x, pr, pc, rows, cols);
      row_col_merge_launch(
          merge_blocks, raw_stream, pr, pc, row_max, col_max, rows, cols);
      row_col_quant_launch(
          blocks, raw_stream, x, row_max, col_max, q_row, q_col, rows, cols);
      return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("RowColInt8Quant", submit);
    return outputs_;
  }

 private:
  torch::Tensor x_;
  Outputs outputs_;
  torch::Tensor partial_;
  uint32_t rows_;
  uint32_t cols_;
  uint32_t tiles_;
  uint32_t blocks_;
  uint32_t merge_blocks_;
};

TORCH_LIBRARY_FRAGMENT(cann_community, m) {
  m.class_<DirectPlan>("RowColInt8QuantPlan")
      .def(torch::init<torch::Tensor>())
      .def("run", &DirectPlan::run)
      .def("outputs", &DirectPlan::outputs)
      .def("workspace_bytes", &DirectPlan::workspace_bytes);
}

}  // namespace
}  // namespace xllm::kernel::npu::row_col_int8_quant

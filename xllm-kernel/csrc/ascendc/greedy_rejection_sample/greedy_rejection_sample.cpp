/* Copyright 2026-2027 The xLLM Authors.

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

#include "csrc/ascendc/greedy_rejection_sample/greedy_rejection_sample.h"

#include <acl/acl.h>
#include <c10/util/Logging.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "csrc/ascendc/greedy_rejection_sample/launch.h"

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

const char* metadata_error(const torch::Tensor& input) {
  if (!input.defined()) {
    return " must be defined";
  }
  if (input.device().type() != c10::DeviceType::PrivateUse1) {
    return " must be on NPU";
  }
  if (input.dim() != 2) {
    return " must be rank two";
  }
  if (input.scalar_type() != torch::kInt32 &&
      input.scalar_type() != torch::kInt64) {
    return " must contain int32 or int64 token IDs";
  }

  // Offsets are relative to data_ptr(), which already includes storage_offset.
  int64_t span = input.numel() == 0 ? 0 : 1;
  for (int64_t dim = 0; dim < input.dim(); ++dim) {
    const int64_t stride = input.stride(dim);
    if (input.size(dim) > kInt32Max) {
      return " shape exceeds INT32";
    }
    if (stride < 0) {
      return " requires nonnegative strides";
    }
    if (stride > kInt32Max) {
      return " stride exceeds INT32";
    }
    if (span != 0 && stride != 0) {
      if (input.size(dim) - 1 > (kInt32Max - span) / stride) {
        return " physical span exceeds INT32";
      }
      span += (input.size(dim) - 1) * stride;
    }
  }
  if (span != 0) {
    const uint64_t storage_elements =
        input.storage().nbytes() / input.element_size();
    const uint64_t offset = static_cast<uint64_t>(input.storage_offset());
    if (offset > storage_elements ||
        static_cast<uint64_t>(span) > storage_elements - offset) {
      return " physical span exceeds storage";
    }
  }
  return nullptr;
}

}  // namespace

std::string validate_greedy_rejection_inputs(
    const GreedyRejectionSampleInputs& inputs) {
  const auto& [draft, target, bonus] = inputs;
  if (const char* error = metadata_error(draft)) {
    return std::string("draft") + error;
  }
  if (const char* error = metadata_error(target)) {
    return std::string("target") + error;
  }
  if (const char* error = metadata_error(bonus)) {
    return std::string("bonus") + error;
  }
  if (draft.device() != target.device() || bonus.device() != target.device()) {
    return "draft, target and bonus must share one NPU";
  }
  if (draft.sizes() != target.sizes()) {
    return "draft and target must have the same shape";
  }
  if (bonus.size(0) != target.size(0) || bonus.size(1) != 1) {
    return "bonus must have shape [batch, 1]";
  }
  const int64_t width = target.size(1);
  if (width >= kInt32Max) {
    return "output width exceeds INT32";
  }
  if (target.size(0) > kInt32Max / (width + 1)) {
    return "output element count exceeds INT32";
  }
  return {};
}

torch::Tensor run_greedy_rejection_sample(
    const GreedyRejectionSampleInputs& inputs) {
  const auto& [draft, target, bonus] = inputs;
  const int64_t batch = target.size(0);
  const int64_t width = target.size(1);
  torch::Tensor masked =
      torch::empty({batch, width + 1}, target.options().dtype(torch::kInt32));
  if (batch == 0) {
    return masked;
  }

  const auto stream = c10_npu::getCurrentNPUStream(target.device().index());
  c10_npu::NPUStreamGuard stream_guard(stream);
  const int32_t device_id = target.device().index();
  static thread_local int32_t cached_device = -1;
  static thread_local int64_t vector_cores = 0;
  if (device_id != cached_device) {
    const aclError status = aclrtGetDeviceInfo(static_cast<uint32_t>(device_id),
                                               ACL_DEV_ATTR_VECTOR_CORE_NUM,
                                               &vector_cores);
    CHECK(status == ACL_SUCCESS)
        << "Cannot query NPU vector core count, ACL error " << status;
    CHECK(vector_cores > 0) << "No vector cores on NPU " << device_id;
    cached_device = device_id;
  }

  // IDs fit in int32. On Ascend the low word of an int64 comes first, so
  // strides in 32-bit words cover mixed dtypes without casts or tensor copies.
  const auto word_stride = [](const torch::Tensor& input, int64_t dim) {
    return static_cast<uint32_t>(input.stride(dim) *
                                 (input.element_size() / sizeof(int32_t)));
  };
  GreedyRejectionSampleParams params;
  params.batch = static_cast<uint32_t>(batch);
  params.width = static_cast<uint32_t>(width);
  params.draft_row_stride = word_stride(draft, /*dim=*/0);
  params.draft_col_stride = word_stride(draft, /*dim=*/1);
  params.target_row_stride = word_stride(target, /*dim=*/0);
  params.target_col_stride = word_stride(target, /*dim=*/1);
  params.bonus_row_stride = word_stride(bonus, /*dim=*/0);
  launch_greedy_rejection_sample(
      static_cast<int32_t*>(draft.data_ptr()),
      static_cast<int32_t*>(target.data_ptr()),
      static_cast<const int32_t*>(bonus.data_ptr()),
      masked.data_ptr<int32_t>(),
      params,
      static_cast<uint32_t>(std::min(batch, vector_cores)),
      stream.stream());
  return masked;
}

}  // namespace xllm::kernel::npu

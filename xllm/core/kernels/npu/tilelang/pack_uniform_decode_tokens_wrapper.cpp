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

#include <c10/core/DeviceType.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <array>
#include <cstdint>
#include <limits>

#include "core/kernels/npu/tilelang/dispatch_registry.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

#ifndef XLLM_TL_PACK_UNIFORM_DECODE_TOKENS_REGISTRY_INC
#error "XLLM_TL_PACK_UNIFORM_DECODE_TOKENS_REGISTRY_INC is not defined"
#endif

namespace xllm::kernel::npu::tilelang {
namespace {

constexpr size_t kFollowingTokenSlots = 5;

#include XLLM_TL_PACK_UNIFORM_DECODE_TOKENS_REGISTRY_INC

void check_tokens(const torch::Tensor& tokens, torch::ScalarType dtype) {
  CHECK(tokens.defined() &&
        tokens.device().type() == c10::DeviceType::PrivateUse1)
      << "decode token packing requires NPU tensors";
  CHECK_EQ(tokens.scalar_type(), dtype);
  CHECK(tokens.is_contiguous());
}

}  // namespace

bool has_uniform_decode_token_packing(int32_t q_len) {
  return find_pack_uniform_decode_tokens_kernel_entry(
             make_pack_uniform_decode_tokens_specialization(
                 PackUniformDecodeTokensQueryWidth{q_len})) != nullptr;
}

void pack_uniform_decode_tokens(
    const torch::Tensor& base_tokens,
    const std::vector<torch::Tensor>& next_tokens_by_step,
    torch::Tensor& persistent_tokens) {
  CHECK_LE(next_tokens_by_step.size(), kFollowingTokenSlots);
  const int32_t query_width =
      static_cast<int32_t>(next_tokens_by_step.size()) + 1;
  const auto specialization = make_pack_uniform_decode_tokens_specialization(
      PackUniformDecodeTokensQueryWidth{query_width});
  const auto* entry =
      find_pack_uniform_decode_tokens_kernel_entry(specialization);
  CHECK(entry != nullptr)
      << "decode token packing has no compiled variant for width "
      << query_width << ": "
      << available_pack_uniform_decode_tokens_variant_keys();

  check_tokens(base_tokens, torch::kInt32);
  CHECK_EQ(base_tokens.numel() % query_width, 0);
  const int64_t batch_size = base_tokens.numel() / query_width;
  CHECK_GT(batch_size, 0);
  CHECK_LE(batch_size, std::numeric_limits<int32_t>::max());
  check_tokens(persistent_tokens, /*dtype=*/torch::kInt32);
  constexpr int64_t kSingleRequestWriteWidth = 8;
  CHECK_GE(persistent_tokens.numel(),
           batch_size == 1 ? kSingleRequestWriteWidth : base_tokens.numel());
  CHECK_EQ(persistent_tokens.device(), base_tokens.device())
      << "persistent and source tokens must be on the same NPU";
  for (const auto& token : next_tokens_by_step) {
    check_tokens(token, torch::kInt64);
    CHECK_EQ(token.numel(), batch_size);
    CHECK_EQ(token.device(), base_tokens.device())
        << "all decode token inputs must be on the same NPU";
  }

  aclrtStream stream =
      c10_npu::getCurrentNPUStream(base_tokens.device().index()).stream();
  std::array<uint8_t*, kFollowingTokenSlots> step_ptrs;
  step_ptrs.fill(
      reinterpret_cast<uint8_t*>(const_cast<void*>(base_tokens.data_ptr())));
  for (size_t index = 0; index < next_tokens_by_step.size(); ++index) {
    step_ptrs[index] = reinterpret_cast<uint8_t*>(
        const_cast<void*>(next_tokens_by_step[index].data_ptr()));
  }
  entry->fn(
      reinterpret_cast<uint8_t*>(const_cast<void*>(base_tokens.data_ptr())),
      step_ptrs[0],
      step_ptrs[1],
      step_ptrs[2],
      step_ptrs[3],
      step_ptrs[4],
      reinterpret_cast<uint8_t*>(persistent_tokens.data_ptr()),
      static_cast<int32_t>(batch_size),
      persistent_tokens.numel(),
      stream);
}

}  // namespace xllm::kernel::npu::tilelang

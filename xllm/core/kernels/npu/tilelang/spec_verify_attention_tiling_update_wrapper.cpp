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

#include <c10/core/DeviceType.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/torch_npu.h>

#include <limits>

#include "acl/acl.h"
#include "core/kernels/npu/tilelang/dispatch_registry.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

#ifndef XLLM_TL_SPEC_VERIFY_ATTENTION_TILING_UPDATE_REGISTRY_INC
#error "XLLM_TL_SPEC_VERIFY_ATTENTION_TILING_UPDATE_REGISTRY_INC is not defined"
#endif

namespace xllm::kernel::npu::tilelang {
namespace {
#include XLLM_TL_SPEC_VERIFY_ATTENTION_TILING_UPDATE_REGISTRY_INC

static_assert(kSpecVerifyAttentionTilingUpdateRegistry.size() == 1);
static_assert(kSpecVerifyAttentionTilingUpdateRegistry.front().spec.dtype ==
              TilelangDType::kInt32);
}  // namespace

void spec_verify_attention_tiling_update(
    const torch::Tensor& src_kv_seq_lens,
    torch::Tensor& tiling_data,
    const PagedAttentionTilingLayout& layout,
    int32_t block_size,
    int32_t max_kv_seq_len,
    uint32_t kv_split_core_count) {
  CHECK_EQ(src_kv_seq_lens.device().type(), c10::DeviceType::PrivateUse1);
  CHECK_EQ(tiling_data.device(), src_kv_seq_lens.device())
      << "attention tiling source and destination must be on the same NPU";
  CHECK_EQ(src_kv_seq_lens.scalar_type(), torch::kInt32);
  CHECK_EQ(tiling_data.scalar_type(), torch::kInt32);
  const int64_t num_rows = src_kv_seq_lens.numel();
  const auto required_words =
      paged_attention_tiling_required_words(layout, num_rows);
  CHECK(required_words.has_value())
      << "attention tiling layout cannot represent " << num_rows << " rows";
  CHECK_GE(tiling_data.numel(), layout.buffer_words);
  for (const int64_t offset : {layout.max_kv_seq_len_offset,
                               layout.kv_split_length_offset,
                               layout.row_kv_seq_len_offset,
                               layout.row_stride_words}) {
    CHECK_LE(offset, std::numeric_limits<int32_t>::max());
  }
  CHECK_GT(max_kv_seq_len, 0);
  CHECK_GT(kv_split_core_count, 0);
  CHECK_LE(num_rows, std::numeric_limits<int32_t>::max());
  const int64_t num_kv_blocks = 1 + (max_kv_seq_len - 1) / block_size;
  const int64_t kv_split_length =
      ((num_kv_blocks + kv_split_core_count - 1) / kv_split_core_count) *
      block_size;
  CHECK_LE(kv_split_length, std::numeric_limits<int32_t>::max());
  CHECK(src_kv_seq_lens.is_contiguous());
  CHECK(tiling_data.is_contiguous());
  aclrtStream stream =
      c10_npu::getCurrentNPUStream(src_kv_seq_lens.device().index()).stream();
  kSpecVerifyAttentionTilingUpdateRegistry.front().fn(
      reinterpret_cast<uint8_t*>(const_cast<void*>(src_kv_seq_lens.data_ptr())),
      reinterpret_cast<uint8_t*>(tiling_data.data_ptr()),
      max_kv_seq_len,
      static_cast<int32_t>(kv_split_length),
      static_cast<int32_t>(layout.max_kv_seq_len_offset),
      static_cast<int32_t>(layout.kv_split_length_offset),
      static_cast<int32_t>(layout.row_kv_seq_len_offset),
      static_cast<int32_t>(layout.row_stride_words),
      num_rows,
      tiling_data.numel(),
      stream);
}

}  // namespace xllm::kernel::npu::tilelang
